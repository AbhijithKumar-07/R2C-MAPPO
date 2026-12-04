"""
Headless Reproducible MARL Trainer for R2C-MAPPO and Baselines.
Runs completely independently of FastAPI, WebSockets, and the frontend.
Supports vectorized rollouts, channel simulation, validation checkpointing,
resume from checkpoint, and JSON/CSV artifact logging.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import hashlib
import json
import time
import numpy as np
import torch

from backend.app.communication.channel import StochasticChannelSimulator
from backend.app.communication.link_model import ChannelConfig
from backend.app.communication.message_cache import AoIMessageCache
from backend.app.envs.layout_generator import TRAIN_LAYOUT_SEEDS, VAL_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseEnv, WarehouseRewardConfig
from backend.app.envs.wrappers import VectorizedWarehouseEnv
from backend.app.rl.common.masked_buffer import MaskedMultiAgentRolloutBuffer
from backend.app.rl.r2c.r2c_mappo import R2CConfig, R2CMAPPOPolicy


@dataclass
class TrainRunConfig:
    experiment_name: str = "r2c_mappo_pilot"
    algorithm: str = "r2c_mappo"
    seed: int = 42
    total_env_steps: int = 20000
    num_envs: int = 4
    rollout_steps: int = 64
    eval_interval_updates: int = 5
    eval_episodes: int = 6
    checkpoint_interval_updates: int = 10
    output_dir: str = "artifacts/runs/default"
    resume_from: Optional[str] = None

    warehouse: WarehouseConfig = field(default_factory=WarehouseConfig)
    reward: WarehouseRewardConfig = field(default_factory=WarehouseRewardConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    r2c_overrides: Dict[str, Any] = field(default_factory=dict)

    def config_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def build_policy_for_run(cfg: TrainRunConfig, obs_dim: int, state_dim: int, device: torch.device) -> R2CMAPPOPolicy:
    if cfg.resume_from:
        return R2CMAPPOPolicy.load_checkpoint(Path(cfg.resume_from), device=device, load_optimizers=True, restore_rng=True)

    r2c_cfg = R2CConfig.preset(
        algorithm=cfg.algorithm,
        obs_dim=obs_dim,
        state_dim=state_dim,
        max_agents=cfg.warehouse.max_agents,
    )
    r2c_cfg.lambda_msg = cfg.reward.comm_msg_cost
    r2c_cfg.lambda_byte = cfg.reward.comm_byte_cost
    r2c_cfg.step_duration_ms = cfg.channel.step_duration_ms
    r2c_cfg.comm_range = cfg.channel.comm_range
    for k, v in cfg.r2c_overrides.items():
        if hasattr(r2c_cfg, k):
            setattr(r2c_cfg, k, v)
    return R2CMAPPOPolicy(r2c_cfg, device=device)


def resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device.lower() != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HeadlessMARLTrainer:
    """
    Reproducible headless CTDE trainer supporting R2C-MAPPO, ablations, and baselines.
    """

    def __init__(
        self,
        run_config: TrainRunConfig,
        device: Optional[torch.device | str] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.cfg = run_config
        self.device = resolve_device(device)
        self.progress_callback = progress_callback

        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        # Configure training layout pool
        train_wh_cfg = WarehouseConfig(**asdict(self.cfg.warehouse))
        if train_wh_cfg.seed_pool is None:
            train_wh_cfg.seed_pool = TRAIN_LAYOUT_SEEDS[:500]
        self.vec_env = VectorizedWarehouseEnv(
            num_envs=self.cfg.num_envs,
            config=train_wh_cfg,
            reward_config=self.cfg.reward,
        )

        self.policy = build_policy_for_run(
            self.cfg,
            obs_dim=self.vec_env.obs_dim,
            state_dim=self.vec_env.state_dim,
            device=self.device,
        )

        self.channels = [
            StochasticChannelSimulator(ChannelConfig(**asdict(self.cfg.channel)))
            for _ in range(self.cfg.num_envs)
        ]
        self.caches = [
            AoIMessageCache(
                message_dim=self.policy.config.message_dim,
                cache_max_age_steps=self.policy.config.cache_max_age_steps,
                step_duration_ms=self.cfg.channel.step_duration_ms,
                use_cache=self.policy.config.use_message_cache,
                use_aoi=self.policy.config.use_aoi_features,
                use_stale_prediction=self.policy.config.use_stale_prediction,
                cache_decay_alpha=self.policy.config.cache_decay_alpha,
                unnorm_freshness_gate=self.policy.config.use_unnorm_freshness_gate,
            )
            for _ in range(self.cfg.num_envs)
        ]

        self.buffer = MaskedMultiAgentRolloutBuffer(
            rollout_steps=self.cfg.rollout_steps,
            num_envs=self.cfg.num_envs,
            max_agents=self.cfg.warehouse.max_agents,
            obs_dim=self.vec_env.obs_dim,
            state_dim=self.vec_env.state_dim,
            action_dim=self.policy.config.action_dim,
            hidden_dim=self.policy.config.hidden_dim,
            comm_context_dim=self.policy.raw_comm_context_dim,
            max_recipients=self.policy.config.max_recipients,
            max_cached_peers=self.policy.config.max_recipients,
            raw_msg_dim=self.policy.config.message_dim,
            device=self.device,
            gamma=self.policy.config.gamma,
            gae_lambda=self.policy.config.gae_lambda,
        )

        self.out_dir = Path(self.cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _reset_env_comm(self, env_idx: int, seed: int) -> None:
        env = self.vec_env.envs[env_idx]
        self.channels[env_idx].reset(env.active_agent_ids, seed=seed)
        self.caches[env_idx].reset(env.active_agent_ids)

    def evaluate_validation(self, num_episodes: Optional[int] = None) -> Dict[str, Any]:
        """Runs deterministic validation episodes on disjoint VAL_LAYOUT_SEEDS."""
        from backend.app.evaluation.suite import evaluate_policy_episodes

        n_eps = num_episodes or self.cfg.eval_episodes
        val_wh = WarehouseConfig(**asdict(self.cfg.warehouse))
        val_wh.seed_pool = VAL_LAYOUT_SEEDS[:100]
        return evaluate_policy_episodes(
            policy=self.policy,
            warehouse_config=val_wh,
            reward_config=self.cfg.reward,
            channel_config=self.cfg.channel,
            seeds=[5000 + i for i in range(n_eps)],
            deterministic=True,
        )

    def train(self) -> Dict[str, Any]:
        """Executes the full headless training loop and persists logs & checkpoints."""
        start_time = time.time()
        E = self.cfg.num_envs
        N = self.cfg.warehouse.max_agents
        H = self.policy.config.hidden_dim

        # Save run metadata
        meta = {
            "config": asdict(self.cfg),
            "config_hash": self.cfg.config_hash(),
            "r2c_config": asdict(self.policy.config),
            "actor_params": sum(p.numel() for p in self.policy.actor.parameters()),
            "torch_version": torch.__version__,
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
        }
        (self.out_dir / "run_config.json").write_text(json.dumps(meta, indent=2, default=str))

        obs_b, state_b, mask_b, _ = self.vec_env.reset(base_seed=self.cfg.seed)
        for e_idx in range(E):
            self._reset_env_comm(e_idx, self.cfg.seed + e_idx * 31)

        prev_obs_b = obs_b.copy()
        hidden_b = np.zeros((E, N, H), dtype=np.float32)
        last_send_step = np.full((E, N), -100, dtype=np.int64)

        steps_per_update = E * self.cfg.rollout_steps
        total_env_steps = self.policy.total_steps
        remaining_steps = max(0, self.cfg.total_env_steps - total_env_steps) if self.cfg.resume_from else self.cfg.total_env_steps
        num_updates = max(1, int(np.ceil(remaining_steps / steps_per_update))) if remaining_steps > 0 else 0

        history: List[Dict[str, Any]] = []
        hist_file = self.out_dir / "train_history.json"
        if self.cfg.resume_from and hist_file.exists():
            try:
                history = json.loads(hist_file.read_text())
            except Exception:
                history = []
        start_upd = (history[-1]["update"] + 1) if history else 1

        recent_ep_returns: List[float] = []
        recent_ep_orders: List[int] = []
        recent_ep_colls: List[int] = []
        recent_ep_att_msgs: List[int] = []
        recent_ep_pdr: List[float] = []
        recent_ep_aoi_ms: List[float] = []
        recent_ep_comm_cost: List[float] = []
        best_val_return = max(
            (float(r["val_return"]) for r in history if "val_return" in r),
            default=-float("inf"),
        )
        best_ckpt_path = self.ckpt_dir / "best_val.pt"
        latest_ckpt_path = self.ckpt_dir / "latest.pt"

        start_total_steps = total_env_steps
        ep_accum_reward = np.zeros(E, dtype=np.float32)

        for offset in range(num_updates):
            upd = start_upd + offset
            self.buffer.reset()
            self.policy.set_eval_mode()
            rollout_gate_probs: List[float] = []
            rollout_k_vals: List[float] = []
            rollout_triggers = 0
            rollout_active_robot_steps = 0

            for _ in range(self.cfg.rollout_steps):
                curr_steps = [env.current_step for env in self.vec_env.envs]
                # Preserve exact input GRU hidden state used to produce this step's actions/log_probs
                step_input_hidden = hidden_b.copy()
                step_out = self.policy.step_communication_and_act(
                    env_list=self.vec_env.envs,
                    channels=self.channels,
                    caches=self.caches,
                    obs_batch=obs_b,
                    state_batch=state_b,
                    active_masks=mask_b,
                    hidden_states=step_input_hidden,
                    prev_obs_batch=prev_obs_b,
                    last_send_step=last_send_step,
                    current_steps=curr_steps,
                    deterministic=False,
                    update_norm=True,
                )

                active_bool = mask_b > 0.5
                if np.any(active_bool):
                    rollout_gate_probs.append(float(np.mean(step_out["gate_probs"][active_bool])))
                    rollout_k_vals.append(float(np.mean(step_out["k_decisions"][active_bool])))
                    rollout_triggers += int(np.sum(step_out["gate_decisions"][active_bool] > 0.5))
                    rollout_active_robot_steps += int(np.sum(active_bool))

                next_obs_b, next_state_b, rew_b, done_b, next_mask_b, infos_list = self.vec_env.step(
                    actions_batch=step_out["actions"],
                    comm_decisions_list=step_out["comm_decisions_list"],
                    auto_reset=True,
                    reset_seed_base=self.cfg.seed * 100 + upd * 17,
                )

                next_prev_obs_b = obs_b.copy()
                # Extract realized collision/near-miss targets for auxiliary risk supervision
                risk_targets = np.zeros((E, N, 1), dtype=np.float32)
                for e_idx, env in enumerate(self.vec_env.envs):
                    inf = infos_list[e_idx]
                    ep_accum_reward[e_idx] += float(np.sum(rew_b[e_idx])) / max(float(np.sum(mask_b[e_idx])), 1.0)

                    for aid in env.active_agent_ids:
                        slot = env.robots[aid].slot_idx
                        rob_inf = inf.get(aid, {})
                        if isinstance(rob_inf, dict):
                            has_haz = (
                                len(rob_inf.get("agent_collisions", [])) > 0
                                or len(rob_inf.get("obstacle_collisions", [])) > 0
                                or len(rob_inf.get("rack_collisions", [])) > 0
                                or rob_inf.get("near_misses", 0) > 0
                            )
                            risk_targets[e_idx, slot, 0] = 1.0 if has_haz else 0.0

                    if "_episode_metrics" in inf:
                        ep_m = inf["_episode_metrics"]
                        ch_m = self.channels[e_idx].metrics
                        recent_ep_returns.append(float(ep_accum_reward[e_idx]))
                        recent_ep_orders.append(int(ep_m["completed_orders"]))
                        recent_ep_colls.append(int(ep_m["total_collisions"]))
                        recent_ep_att_msgs.append(int(ch_m.attempted_messages))
                        if ch_m.packet_delivery_ratio is not None:
                            recent_ep_pdr.append(float(ch_m.packet_delivery_ratio))
                        recent_ep_aoi_ms.append(float(ch_m.mean_aoi_ms))
                        recent_ep_comm_cost.append(float(ep_m["reward_breakdown"].get("comm_cost", 0.0)))
                        ep_accum_reward[e_idx] = 0.0
                        # Reset comm channel, cache, hidden state & prev_obs for the new episode
                        self._reset_env_comm(e_idx, self.cfg.seed + env.episode_idx * 37 + e_idx)
                        hidden_b[e_idx] = 0.0
                        last_send_step[e_idx] = -100
                        next_prev_obs_b[e_idx] = next_obs_b[e_idx].copy()
                    else:
                        hidden_b[e_idx] = step_out["next_hidden"][e_idx]

                self.buffer.insert(
                    obs=step_out["norm_obs"],
                    states=state_b,
                    active_masks=mask_b,
                    actions=step_out["actions"],
                    action_log_probs=step_out["action_log_probs"],
                    rewards=rew_b,
                    dones=done_b,
                    values=step_out["values"],
                    gate_decisions=step_out["gate_decisions"],
                    gate_log_probs=step_out["gate_log_probs"],
                    k_decisions=step_out["k_decisions"],
                    k_log_probs=step_out["k_log_probs"],
                    recipient_slots=step_out["recipient_slots"],
                    recipient_log_probs=step_out["recipient_log_probs"],
                    candidate_feats=step_out["candidate_feats"],
                    candidate_masks=step_out["candidate_masks"],
                    comm_contexts=step_out["raw_comm_contexts"],
                    cached_raw_slots=step_out.get("cached_raw_slots"),
                    cached_raw_weights=step_out.get("cached_raw_weights"),
                    tx_staleness=step_out.get("tx_staleness"),
                    delta_obs=step_out["delta_obs"],
                    hidden_states=step_input_hidden,
                    risk_targets=risk_targets,
                )

                prev_obs_b = next_prev_obs_b
                obs_b = next_obs_b
                state_b = next_state_b
                mask_b = next_mask_b
                total_env_steps += E

            # Bootstrap value at horizon end
            next_vals = self.policy.compute_values(obs_b, state_b, mask_b)
            self.buffer.compute_gae(next_vals, np.zeros((E, N), dtype=np.float32))
            train_progress = total_env_steps / max(float(self.cfg.total_env_steps), 1.0)
            self.policy.update_lr_schedule(train_progress)
            losses = self.policy.train_step(self.buffer)
            rollout_comm_rate = float(rollout_triggers / max(rollout_active_robot_steps, 1))
            dual_lambda = self.policy.update_dual_rate(rollout_comm_rate, progress=train_progress)
            if self.policy.config.invalidate_cache_on_update:
                for c in self.caches:
                    c.invalidate_all()
            self.policy.total_steps = total_env_steps
            self.policy.total_episodes += len(recent_ep_returns)

            # Channel & rollout comm stats (prefer completed-episode averages when available)
            if recent_ep_att_msgs:
                mean_att_msgs = float(np.mean(recent_ep_att_msgs[-20:]))
                mean_pdr: Optional[float] = float(np.mean(recent_ep_pdr[-20:])) if recent_ep_pdr else None
                mean_aoi_ms = float(np.mean(recent_ep_aoi_ms[-20:])) if recent_ep_aoi_ms else 0.0
            else:
                att_vals = [ch.metrics.attempted_messages for ch in self.channels]
                pdr_vals = [ch.metrics.packet_delivery_ratio for ch in self.channels if ch.metrics.packet_delivery_ratio is not None]
                aoi_vals = [ch.metrics.mean_aoi_ms for ch in self.channels]
                mean_att_msgs = float(np.mean(att_vals))
                mean_pdr = float(np.mean(pdr_vals)) if pdr_vals else None
                mean_aoi_ms = float(np.mean(aoi_vals)) if aoi_vals else 0.0

            mean_ret = float(np.mean(recent_ep_returns[-20:])) if recent_ep_returns else float(np.mean(self.buffer.rewards[:self.buffer.step]) * self.cfg.rollout_steps)
            return_std = float(np.std(recent_ep_returns[-20:], ddof=1)) if len(recent_ep_returns) > 1 else 0.0
            mean_orders = float(np.mean(recent_ep_orders[-20:])) if recent_ep_orders else 0.0
            mean_colls = float(np.mean(recent_ep_colls[-20:])) if recent_ep_colls else 0.0
            mean_comm_cost = float(np.mean(recent_ep_comm_cost[-20:])) if recent_ep_comm_cost else 0.0
            elapsed_wall = max(time.time() - start_time, 1e-6)
            fps = float((total_env_steps - start_total_steps) / elapsed_wall)

            if not (np.isfinite(mean_ret) and np.isfinite(return_std)):
                raise FloatingPointError(f"Non-finite episode return detected at upd={upd}: mean_ret={mean_ret}")

            log_row: Dict[str, Any] = {
                "update": upd,
                "env_steps": total_env_steps,
                "wall_time_s": round(elapsed_wall, 2),
                "fps": round(fps, 1),
                "mean_return": round(mean_ret, 4),
                "return_std": round(return_std, 4),
                "mean_orders": round(mean_orders, 3),
                "mean_collisions": round(mean_colls, 3),
                "actor_loss": round(losses["actor_loss"], 5),
                "critic_loss": round(losses["critic_loss"], 5),
                "comm_loss": round(losses["comm_loss"], 5),
                "risk_loss": round(losses["risk_loss"], 5),
                "entropy": round(losses["entropy"], 5),
                "explained_variance": round(losses["explained_variance"], 4),
                "mean_pdr": round(mean_pdr, 4) if mean_pdr is not None else None,
                "mean_attempted_msgs": round(mean_att_msgs, 2),
                "mean_gate_prob": round(float(np.mean(rollout_gate_probs)) if rollout_gate_probs else 0.0, 4),
                "mean_k_selected": round(float(np.mean(rollout_k_vals)) if rollout_k_vals else 0.0, 3),
                "comm_rate": round(rollout_comm_rate, 4),
                "comm_dual_lambda": round(dual_lambda, 4),
                "mean_comm_cost": round(mean_comm_cost, 4),
                "mean_aoi_ms": round(mean_aoi_ms, 2),
            }

            if upd % self.cfg.eval_interval_updates == 0 or offset == num_updates - 1:
                val_res = self.evaluate_validation()
                log_row["val_return"] = val_res["mean_return"]
                log_row["val_orders"] = val_res["mean_completed_orders"]
                log_row["val_collisions"] = val_res["mean_collisions"]
                log_row["val_attempted_msgs"] = val_res["mean_attempted_messages"]
                log_row["val_pdr"] = val_res["pdr_stats"]["mean"]
                if val_res["mean_return"] >= best_val_return:
                    best_val_return = val_res["mean_return"]
                    self.policy.save_checkpoint(best_ckpt_path, metadata={"val": val_res, "update": upd, "env_steps": total_env_steps})

            history.append(log_row)
            if upd % self.cfg.checkpoint_interval_updates == 0 or offset == num_updates - 1:
                self.policy.save_checkpoint(latest_ckpt_path, metadata={"update": upd, "env_steps": total_env_steps})
                if offset == num_updates - 1:
                    self.policy.save_checkpoint(self.ckpt_dir / "final.pt", metadata={"update": upd, "env_steps": total_env_steps})
                elif self.cfg.checkpoint_interval_updates >= 16:
                    self.policy.save_checkpoint(self.ckpt_dir / f"step_{total_env_steps}.pt", metadata={"update": upd, "env_steps": total_env_steps})
                hist_file.write_text(json.dumps(history, indent=2))

            if self.progress_callback is not None:
                self.progress_callback(log_row)

        hist_file.write_text(json.dumps(history, indent=2))
        return {
            "experiment_name": self.cfg.experiment_name,
            "algorithm": self.cfg.algorithm,
            "seed": self.cfg.seed,
            "total_env_steps": total_env_steps,
            "wall_time_s": round(time.time() - start_time, 2),
            "best_val_return": best_val_return,
            "best_checkpoint": str(best_ckpt_path),
            "latest_checkpoint": str(latest_ckpt_path),
            "history": history,
        }
