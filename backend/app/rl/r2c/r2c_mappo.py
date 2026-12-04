"""
R2C-MAPPO: Reliability- and Risk-Aware Communication-Efficient Multi-Agent PPO.
Integrates all five components under a unified CTDE MAPPO optimization loop with
clean per-module ablation switches and fair baseline modes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from backend.app.communication.channel import StochasticChannelSimulator
from backend.app.communication.link_model import ChannelConfig
from backend.app.communication.message_cache import AoIMessageCache
from backend.app.rl.common.continuous_networks import (
    CentralizedValueCritic,
    ContinuousActor,
    RunningMeanStd,
)
from backend.app.rl.common.masked_buffer import MaskedMultiAgentRolloutBuffer
from backend.app.rl.r2c.event_trigger import RiskInfoEventTrigger
from backend.app.rl.r2c.recipient_router import ReliabilityAwareAdaptiveRouter
from backend.app.rl.r2c.risk_estimator import InteractionRiskEstimator
from backend.app.rl.r2c.stale_state_estimator import (
    R2CMessageEncoder,
    StaleStateContextProjector,
)
from backend.app.rl.r2c.temporal_encoder import TemporalContextEncoder


@dataclass
class R2CConfig:
    """Unified configuration & ablation flags for R2C-MAPPO and continuous MARL baselines."""
    algorithm_name: str = "r2c_mappo"
    obs_dim: int = 47
    state_dim: int = 90
    action_dim: int = 2
    max_agents: int = 8
    hidden_dim: int = 64
    message_dim: int = 12
    comm_context_dim: int = 16
    max_recipients: int = 3

    # Mode / Baseline switches
    centralized_critic: bool = True   # False -> IPPO
    enable_comm: bool = True          # False -> MAPPO / IPPO without comm
    broadcast_mode: bool = False      # True -> Dense MAPPO / IC3Net broadcast

    # Five R2C-MAPPO component ablation flags
    use_temporal_gru: bool = True
    use_risk_estimator: bool = True
    use_event_trigger: bool = True
    use_adaptive_topk: bool = True
    use_link_reliability: bool = True
    use_message_cache: bool = True
    use_aoi_features: bool = True
    use_stale_prediction: bool = True

    fixed_k: int = 1
    min_cooldown_steps: int = 0
    cache_max_age_steps: int = 10
    step_duration_ms: float = 50.0
    comm_range: float = 10.0

    # R2C-MAPPO v3 upgrade flags (all default to exact v2 behavior for checkpoint reproducibility)
    cache_decay_alpha: float = 0.25
    use_unnorm_freshness_gate: bool = False
    cache_mode: str = "latent"  # "latent" | "raw_reencode" | "ema_target"
    use_kinematic_fusion: bool = False
    ema_encoder_tau: float = 0.05
    invalidate_cache_on_update: bool = False
    trigger_risk_prior_coef: float = 0.0
    trigger_risk_prior_ref: float = 0.25
    trigger_eval_threshold: float = 0.5
    use_risk_aware_trigger_obj: bool = False
    trigger_risk_adv_bonus: float = 0.5
    router_min_k_when_triggered: int = 0
    expose_risk_to_actor: bool = False
    use_residual_mlp: bool = False
    use_smooth_risk_urgency: bool = False
    critic_mode: str = "global"  # "global" | "agent_plus_state"
    use_value_clip: bool = False
    value_clip_mode: str = "fixed"  # "fixed" (cfg.clip_param) | "std_scaled"
    lr_schedule: str = "constant"  # "constant" | "cosine"
    lr_min_factor: float = 0.15

    # R2C-MAPPO v4 upgrade flags (default off for backward compatibility with v2/v3/v3.1/v3.2)
    use_intent_kinematics: bool = False
    use_deep_context_projector: bool = False
    use_e2e_raw_comm_grad: bool = False
    use_sender_need_trigger: bool = False
    use_lagrangian_rate_constraint: bool = False
    target_comm_rate: float = 0.20
    rate_penalty_init: float = 0.0
    rate_penalty_lr: float = 0.05
    rate_penalty_max: float = 0.45
    rate_risk_exempt: float = 0.60
    rate_warmup_frac: float = 0.25

    # PPO & optimization hyperparameters
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    lr_comm: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    comm_entropy_coef: float = 0.015
    lambda_risk_aux: float = 0.10
    lambda_msg_aux: float = 0.05
    lambda_msg: float = 0.01
    lambda_byte: float = 0.0001
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    batch_size: int = 128
    normalize_obs: bool = True

    @classmethod
    def preset(cls, algorithm: str, obs_dim: int, state_dim: int, max_agents: int = 8) -> R2CConfig:
        alg = algorithm.lower()
        base = dict(obs_dim=obs_dim, state_dim=state_dim, max_agents=max_agents)
        if alg == "ippo":
            return cls(
                algorithm_name="ippo",
                centralized_critic=False,
                enable_comm=False,
                use_temporal_gru=False,
                use_risk_estimator=False,
                use_event_trigger=False,
                use_adaptive_topk=False,
                use_link_reliability=False,
                use_message_cache=False,
                use_aoi_features=False,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("mappo", "mappo_no_comm"):
            return cls(
                algorithm_name="mappo",
                centralized_critic=True,
                enable_comm=False,
                use_temporal_gru=False,
                use_risk_estimator=False,
                use_event_trigger=False,
                use_adaptive_topk=False,
                use_link_reliability=False,
                use_message_cache=False,
                use_aoi_features=False,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("dense_mappo", "mappo_dense"):
            return cls(
                algorithm_name="dense_mappo",
                centralized_critic=True,
                enable_comm=True,
                broadcast_mode=True,
                use_temporal_gru=False,
                use_risk_estimator=False,
                use_event_trigger=False,
                use_adaptive_topk=False,
                use_link_reliability=False,
                use_message_cache=False,
                use_aoi_features=False,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("ic3net_mappo", "ic3net"):
            return cls(
                algorithm_name="ic3net_mappo",
                centralized_critic=True,
                enable_comm=True,
                broadcast_mode=True,
                use_temporal_gru=True,
                use_risk_estimator=False,
                use_event_trigger=True,
                use_adaptive_topk=False,
                use_link_reliability=False,
                use_message_cache=False,
                use_aoi_features=False,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("tarmac_mappo", "tarmac"):
            return cls(
                algorithm_name="tarmac_mappo",
                centralized_critic=True,
                enable_comm=True,
                broadcast_mode=False,
                use_temporal_gru=False,
                use_risk_estimator=False,
                use_event_trigger=False,
                use_adaptive_topk=False,
                fixed_k=1,
                use_link_reliability=False,
                use_message_cache=False,
                use_aoi_features=False,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("tgn_apc_mappo", "tgn_apc"):
            return cls(
                algorithm_name="tgn_apc_mappo",
                centralized_critic=True,
                enable_comm=True,
                broadcast_mode=True,
                use_temporal_gru=True,
                use_risk_estimator=False,
                use_event_trigger=False,
                use_adaptive_topk=False,
                use_link_reliability=False,
                use_message_cache=True,
                use_aoi_features=True,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("ma_dyrolt_mappo", "ma_dyrolt"):
            return cls(
                algorithm_name="ma_dyrolt_mappo",
                centralized_critic=True,
                enable_comm=True,
                broadcast_mode=False,
                use_temporal_gru=True,
                use_risk_estimator=True,
                use_event_trigger=True,
                use_adaptive_topk=False,
                fixed_k=2,
                use_link_reliability=False,
                use_message_cache=False,
                use_aoi_features=False,
                use_stale_prediction=False,
                **base,
            )
        if alg in ("r2c_mappo_v3", "r2c_v3"):
            return cls(
                algorithm_name="r2c_mappo_v3",
                use_unnorm_freshness_gate=True,
                cache_decay_alpha=0.35,
                cache_max_age_steps=5,
                use_kinematic_fusion=True,
                cache_mode="raw_reencode",
                use_temporal_gru=True,
                use_value_clip=True,
                value_clip_mode="fixed",
                trigger_eval_threshold=0.24,
                lr_schedule="cosine",
                **base,
            )
        if alg in ("r2c_mappo_v3_1", "r2c_v3_1"):
            return cls(
                algorithm_name="r2c_mappo_v3_1",
                use_unnorm_freshness_gate=True,
                cache_decay_alpha=0.35,
                cache_max_age_steps=5,
                use_kinematic_fusion=True,
                cache_mode="raw_reencode",
                use_temporal_gru=True,
                use_value_clip=True,
                value_clip_mode="std_scaled",
                trigger_eval_threshold=0.65,
                lr_schedule="cosine",
                **base,
            )
        if alg in ("r2c_mappo_v3_2", "r2c_v3_2"):
            return cls(
                algorithm_name="r2c_mappo_v3_2",
                use_unnorm_freshness_gate=True,
                cache_decay_alpha=0.35,
                cache_max_age_steps=5,
                use_kinematic_fusion=True,
                cache_mode="raw_reencode",
                use_temporal_gru=True,
                use_value_clip=True,
                value_clip_mode="std_scaled",
                lr_schedule="cosine",
                use_smooth_risk_urgency=True,
                trigger_risk_prior_coef=2.2,
                trigger_risk_prior_ref=0.55,
                comm_entropy_coef=0.002,
                trigger_eval_threshold=0.60,
                **base,
            )
        if alg in ("r2c_mappo_v4", "r2c_v4"):
            return cls(
                algorithm_name="r2c_mappo_v4",
                use_unnorm_freshness_gate=True,
                cache_decay_alpha=0.35,
                cache_max_age_steps=5,
                use_kinematic_fusion=True,
                use_intent_kinematics=True,
                use_e2e_raw_comm_grad=True,
                cache_mode="raw_reencode",
                use_temporal_gru=True,
                use_smooth_risk_urgency=True,
                use_sender_need_trigger=True,
                use_lagrangian_rate_constraint=True,
                trigger_risk_prior_coef=0.0,
                target_comm_rate=0.20,
                rate_penalty_init=0.0,
                rate_penalty_lr=0.05,
                rate_penalty_max=0.45,
                rate_risk_exempt=0.60,
                rate_warmup_frac=0.25,
                comm_entropy_coef=0.012,
                trigger_eval_threshold=0.30,
                use_value_clip=True,
                value_clip_mode="std_scaled",
                lr_schedule="cosine",
                **base,
            )
        return cls(algorithm_name=alg, **base)


class R2CMAPPOPolicy:
    """
    Integrated R2C-MAPPO & Baseline Continuous-Control CTDE Learner.
    All five components work as one cohesive policy and receiver pipeline.
    Exogenous channel drops/delays are environment transitions, never policy actions.
    """

    def __init__(self, config: R2CConfig, device: torch.device = torch.device("cpu")):
        self.config = config
        self.device = device
        self.name = config.algorithm_name

        # Observation & global-state normalizers
        self.obs_rms = RunningMeanStd((config.obs_dim,))
        self.state_rms = RunningMeanStd((config.state_dim,))

        # Component 1: Temporal Encoder & Risk Estimator
        self.temporal_encoder = TemporalContextEncoder(
            obs_dim=config.obs_dim,
            hidden_dim=config.hidden_dim,
            use_temporal_gru=config.use_temporal_gru,
            use_residual_mlp=config.use_residual_mlp,
        ).to(device)

        self.risk_estimator = InteractionRiskEstimator(
            hidden_dim=config.hidden_dim,
            use_risk_estimator=config.use_risk_estimator,
            smooth_urgency=config.use_smooth_risk_urgency,
        ).to(device)

        # Component 2: Event Trigger
        self.event_trigger = RiskInfoEventTrigger(
            hidden_dim=config.hidden_dim,
            min_cooldown_steps=config.min_cooldown_steps,
            use_event_trigger=config.use_event_trigger,
            risk_prior_coef=config.trigger_risk_prior_coef,
            risk_prior_ref=config.trigger_risk_prior_ref,
            eval_threshold=config.trigger_eval_threshold,
            use_sender_need=config.use_sender_need_trigger,
        ).to(device)

        # Component 3: Reliability-Aware Adaptive Top-K Router
        self.router = ReliabilityAwareAdaptiveRouter(
            hidden_dim=config.hidden_dim,
            cand_feat_dim=6,
            max_recipients=config.max_recipients,
            use_adaptive_topk=config.use_adaptive_topk,
            use_link_reliability=config.use_link_reliability,
            fixed_k=config.fixed_k,
            broadcast_mode=config.broadcast_mode,
            min_k_when_triggered=config.router_min_k_when_triggered,
        ).to(device)

        # Component 4/5: Message Encoder & Stale-State Context Projector
        self.message_encoder = R2CMessageEncoder(
            hidden_dim=config.hidden_dim,
            message_dim=config.message_dim,
        ).to(device)

        kin_dim = self._kinematic_dim(config)
        self.context_projector = StaleStateContextProjector(
            message_dim=config.message_dim,
            context_dim=config.comm_context_dim,
            use_aoi_features=config.use_aoi_features,
            kinematic_dim=kin_dim,
            use_deep_projector=config.use_deep_context_projector,
        ).to(device)

        # Optional EMA target encoder for weight-stable cached latent messaging
        self.target_temporal_encoder: Optional[TemporalContextEncoder] = None
        self.target_message_encoder: Optional[R2CMessageEncoder] = None
        if config.cache_mode == "ema_target":
            self.target_temporal_encoder = copy.deepcopy(self.temporal_encoder).to(device)
            self.target_message_encoder = copy.deepcopy(self.message_encoder).to(device)
            for p in self.target_temporal_encoder.parameters():
                p.requires_grad_(False)
            for p in self.target_message_encoder.parameters():
                p.requires_grad_(False)

        # Movement Actor: [z_i^t, (proj(comm_context_i^t)), (risk_score, risk_unc)] -> continuous 2D action
        actor_in_dim = (
            config.hidden_dim
            + (config.comm_context_dim if config.enable_comm else 0)
            + (2 if config.expose_risk_to_actor else 0)
        )
        self.actor = ContinuousActor(
            input_dim=actor_in_dim,
            action_dim=config.action_dim,
            hidden_dim=128,
        ).to(device)

        # Critic: [norm_obs_i, norm_state] (agent-conditioned CTDE), global state s_t, or local obs (IPPO)
        if config.centralized_critic and config.critic_mode == "agent_plus_state":
            critic_in_dim = config.obs_dim + config.state_dim
        elif config.centralized_critic:
            critic_in_dim = config.state_dim
        else:
            critic_in_dim = config.obs_dim
        self.critic = CentralizedValueCritic(state_dim=critic_in_dim, hidden_dim=128).to(device)

        # Optimizers
        actor_params = (
            list(self.temporal_encoder.parameters())
            + list(self.risk_estimator.parameters())
            + list(self.context_projector.parameters())
            + list(self.actor.parameters())
        )
        comm_params = (
            list(self.event_trigger.parameters())
            + list(self.router.parameters())
            + list(self.message_encoder.parameters())
        )
        self.actor_optimizer = optim.Adam(actor_params, lr=config.lr_actor, eps=1e-5)
        self.comm_optimizer = optim.Adam(comm_params, lr=config.lr_comm, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.lr_critic, eps=1e-5)
        self._base_lrs = {
            "actor": float(config.lr_actor),
            "comm": float(config.lr_comm),
            "critic": float(config.lr_critic),
        }

        self.total_steps: int = 0
        self.total_episodes: int = 0
        self.comm_dual_lambda: float = float(config.rate_penalty_init) if config.use_lagrangian_rate_constraint else 0.0

    @staticmethod
    def _kinematic_dim(cfg: R2CConfig) -> int:
        if not cfg.use_kinematic_fusion:
            return 0
        return 12 if cfg.use_intent_kinematics else 8

    @staticmethod
    def _extract_raw_sender_features(obs_t: torch.Tensor, risk_score: torch.Tensor) -> torch.Tensor:
        """Compact 12D decentralized physical/task/risk summary (same 80B wire budget as 12D latent)."""
        kin_task = obs_t[:, [0, 1, 2, 3, 7, 8, 9, 10, 13, 14]]
        min_lidar = obs_t[:, -2:-1]
        return torch.cat([kin_task, risk_score, min_lidar], dim=-1)

    def _compute_sender_need_torch(
        self,
        cand_feats: torch.Tensor,
        cand_masks: torch.Tensor,
        tx_staleness: torch.Tensor,
    ) -> torch.Tensor:
        """Computes decentralized 3D sender-need features [max_pair_risk, tx_staleness, in_range_frac]."""
        masked_risk = cand_feats[..., 0] * cand_masks
        max_pair_risk = masked_risk.max(dim=-1, keepdim=True).values
        in_range_frac = torch.clamp(
            cand_masks.sum(dim=-1, keepdim=True) / max(float(self.config.max_recipients), 1.0),
            0.0,
            1.0,
        )
        return torch.cat([max_pair_risk, tx_staleness, in_range_frac], dim=-1)

    def update_dual_rate(self, observed_comm_rate: float, progress: float = 1.0) -> float:
        """Updates the Lagrangian communication rate multiplier once per rollout update after warmup."""
        if not self.config.use_lagrangian_rate_constraint:
            return 0.0
        if float(progress) < float(self.config.rate_warmup_frac):
            return self.comm_dual_lambda
        err = float(observed_comm_rate) - float(self.config.target_comm_rate)
        step = float(self.config.rate_penalty_lr) * err * (2.0 if err < 0.0 else 1.0)
        self.comm_dual_lambda = float(
            np.clip(
                self.comm_dual_lambda + step,
                0.0,
                float(self.config.rate_penalty_max),
            )
        )
        return self.comm_dual_lambda

    def _build_actor_input(
        self,
        latent: torch.Tensor,
        ctx_proj: Optional[torch.Tensor],
        risk_score: torch.Tensor,
        risk_unc: torch.Tensor,
    ) -> torch.Tensor:
        parts = [latent]
        if self.config.enable_comm and ctx_proj is not None:
            parts.append(ctx_proj)
        if self.config.expose_risk_to_actor:
            parts.append(torch.cat([risk_score.detach(), risk_unc.detach()], dim=-1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def update_lr_schedule(self, progress: float) -> None:
        """Optional cosine LR annealing (only active when lr_schedule='cosine')."""
        if self.config.lr_schedule != "cosine":
            return
        p = float(np.clip(progress, 0.0, 1.0))
        min_f = float(np.clip(self.config.lr_min_factor, 0.01, 1.0))
        scale = min_f + 0.5 * (1.0 - min_f) * (1.0 + float(np.cos(np.pi * p)))
        for opt, key in (
            (self.actor_optimizer, "actor"),
            (self.comm_optimizer, "comm"),
            (self.critic_optimizer, "critic"),
        ):
            new_lr = self._base_lrs[key] * scale
            for pg in opt.param_groups:
                pg["lr"] = new_lr

    @property
    def raw_comm_context_dim(self) -> int:
        return self.config.message_dim + 4 + self._kinematic_dim(self.config)

    def set_eval_mode(self) -> None:
        for mod in (
            self.temporal_encoder,
            self.risk_estimator,
            self.event_trigger,
            self.router,
            self.message_encoder,
            self.context_projector,
            self.actor,
            self.critic,
        ):
            mod.eval()

    def set_train_mode(self) -> None:
        for mod in (
            self.temporal_encoder,
            self.risk_estimator,
            self.event_trigger,
            self.router,
            self.message_encoder,
            self.context_projector,
            self.actor,
            self.critic,
        ):
            mod.train()

    def normalize_obs(self, obs: np.ndarray, update: bool = False, active_mask: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.config.normalize_obs:
            return obs.astype(np.float32)
        if update and active_mask is not None:
            flat_m = active_mask.reshape(-1) > 0.5
            flat_o = obs.reshape(-1, self.config.obs_dim)[flat_m]
            if flat_o.size > 0:
                self.obs_rms.update(flat_o)
        elif update:
            self.obs_rms.update(obs)
        return self.obs_rms.normalize(obs, update=False)

    def normalize_state(self, state: np.ndarray, update: bool = False) -> np.ndarray:
        if not self.config.normalize_obs:
            return state.astype(np.float32)
        if update:
            self.state_rms.update(state)
        return self.state_rms.normalize(state, update=False)

    def _compute_critic_values_np(
        self,
        norm_obs_t: torch.Tensor,
        state_batch: np.ndarray,
        E: int,
        N: int,
        update_state_rms: bool = False,
    ) -> np.ndarray:
        """Evaluates critic values (E, N) cleanly for global, agent_plus_state, or IPPO modes."""
        if not self.config.centralized_critic:
            return self.critic(norm_obs_t).squeeze(-1).cpu().numpy().reshape(E, N).astype(np.float32)
        if self.config.critic_mode == "agent_plus_state":
            norm_st = self.normalize_state(state_batch, update=update_state_rms)
            norm_st_rep = np.repeat(norm_st[:, None, :], N, axis=1).reshape(E * N, -1)
            st_t = torch.as_tensor(norm_st_rep, dtype=torch.float32, device=self.device)
            critic_in = torch.cat([norm_obs_t, st_t], dim=-1)
            return self.critic(critic_in).squeeze(-1).cpu().numpy().reshape(E, N).astype(np.float32)
        st_t = torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
        val_e = self.critic(st_t).squeeze(-1).cpu().numpy()
        return np.repeat(val_e[:, None], N, axis=1).astype(np.float32)

    def step_communication_and_act(
        self,
        env_list: List[Any],
        channels: List[StochasticChannelSimulator],
        caches: List[AoIMessageCache],
        obs_batch: np.ndarray,
        state_batch: np.ndarray,
        active_masks: np.ndarray,
        hidden_states: np.ndarray,
        prev_obs_batch: np.ndarray,
        last_send_step: np.ndarray,
        current_steps: List[int],
        deterministic: bool = False,
        update_norm: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes decentralized step across E environments and N_max padded slots:
        1. Encode temporal context z_i^t and local risk R_i^t.
        2. Query AoI message cache for current receiver context (using ONLY delivered packets so far).
        3. Sample movement action a_i^t ~ pi_move(. | z_i^t, comm_context_i^t).
        4. Sample event-trigger g_i^t and adaptive recipients Recipients_i^t.
        5. Submit attempted transmissions into StochasticChannelSimulator; update caches with arrivals for next step!
        """
        E, N, _ = obs_batch.shape
        norm_obs = self.normalize_obs(obs_batch, update=update_norm, active_mask=active_masks)
        delta_obs = np.linalg.norm(obs_batch - prev_obs_batch, axis=-1, keepdims=True).astype(np.float32)

        # Build decentralized receiver context & sender-side candidate features from local/cached state
        raw_comm_ctx = np.zeros((E, N, self.raw_comm_context_dim), dtype=np.float32)
        cached_raw_slots = np.zeros((E, N, self.config.max_recipients, self.config.message_dim), dtype=np.float32)
        cached_raw_weights = np.zeros((E, N, self.config.max_recipients), dtype=np.float32)
        cand_feats = np.zeros((E, N, N, 6), dtype=np.float32)
        cand_masks = np.zeros((E, N, N), dtype=np.float32)
        mean_aoi_arr = np.ones((E, N, 1), dtype=np.float32)
        mean_unc_arr = np.ones((E, N, 1), dtype=np.float32)
        mean_rel_arr = np.ones((E, N, 1), dtype=np.float32)
        cooldown_arr = np.ones((E, N, 1), dtype=np.float32)
        tx_staleness_arr = np.ones((E, N, 1), dtype=np.float32)

        raw_reencode_slots: List[Tuple[int, int, List[np.ndarray], List[float], float]] = []

        for e_idx, env in enumerate(env_list):
            aids = env.active_agent_ids
            ch = channels[e_idx]
            cache = caches[e_idx]
            t_step = current_steps[e_idx]

            gt_positions = {aid: env.robots[aid].pos for aid in aids} if self.config.use_message_cache else None

            for aid in aids:
                i = env.robots[aid].slot_idx
                rob_i = env.robots[aid]
                steps_since_tx = max(0, t_step - int(last_send_step[e_idx, i]))
                tx_staleness_arr[e_idx, i, 0] = float(
                    np.clip(steps_since_tx / max(self.config.cache_max_age_steps, 1), 0.0, 1.0)
                )
                if self.config.min_cooldown_steps > 0:
                    cooldown_arr[e_idx, i, 0] = 1.0 if steps_since_tx >= self.config.min_cooldown_steps else 0.0

                if not self.config.enable_comm:
                    continue

                agg = cache.aggregate_for_receiver(
                    receiver_id=aid,
                    peer_ids=aids,
                    current_step=t_step,
                    metrics=ch.metrics,
                    ground_truth_positions=gt_positions,
                )
                rels = []
                kin_sum = np.zeros(4, dtype=np.float32)
                kin_weight_sum = 0.0
                top_kin = np.zeros(4, dtype=np.float32)
                top_intent = np.zeros(4, dtype=np.float32)
                top_urgency = -1.0
                reencode_payloads: List[np.ndarray] = []
                reencode_weights: List[float] = []

                scale_p = max(env.config.sensor_range * 1.5, 1e-4)
                scale_v = max(2.0 * env.config.max_agent_speed, 1e-6)

                for o_aid in aids:
                    if o_aid == aid:
                        continue
                    j = env.robots[o_aid].slot_idx
                    rob_j = env.robots[o_aid]

                    # Strictly decentralized: use cached estimate if available, else local sensor within sensor_range
                    est_j = agg["estimates"].get(o_aid)
                    dist_true = float(np.linalg.norm(rob_j.pos - rob_i.pos))
                    in_comm_range = dist_true <= ch.config.comm_range

                    if est_j is not None and est_j.has_data:
                        pos_j, vel_j = est_j.predicted_pos, est_j.predicted_vel
                        aoi_norm = float(np.clip(est_j.aoi_steps / max(self.config.cache_max_age_steps, 1), 0.0, 1.0))
                        unc_j = float(est_j.uncertainty)
                    elif in_comm_range and dist_true <= env.config.sensor_range:
                        pos_j, vel_j = rob_j.pos, rob_j.vel
                        aoi_norm = 0.2
                        unc_j = 0.2
                    else:
                        # Out of sensor range and no cached data: fallback unknown neighbor
                        pos_j = rob_i.pos + np.array([env.config.sensor_range, 0.0], dtype=np.float32)
                        vel_j = np.zeros(2, dtype=np.float32)
                        aoi_norm = 1.0
                        unc_j = 1.0

                    r_ij, d_norm = InteractionRiskEstimator.compute_pairwise_risk_scalar(
                        rob_i.pos, rob_i.vel, pos_j, vel_j,
                        combined_radius=rob_i.radius * 2.0,
                        sensor_range=env.config.sensor_range,
                    )

                    if est_j is not None and est_j.has_data:
                        w_j = agg.get("peer_weights", {}).get(o_aid, 1.0)
                        if self.config.cache_mode == "raw_reencode":
                            reencode_payloads.append(est_j.payload)
                            reencode_weights.append(w_j)
                        if self.config.use_kinematic_fusion:
                            rel_d = np.clip((pos_j - rob_i.pos) / scale_p, -1.0, 1.0)
                            rel_v = np.clip((vel_j - rob_i.vel) / scale_v, -1.0, 1.0)
                            urg = w_j * (0.5 + r_ij)
                            kin_vec = np.array([rel_d[0], rel_d[1], rel_v[0], rel_v[1]], dtype=np.float32)
                            kin_sum += urg * kin_vec
                            kin_weight_sum += urg
                            if urg > top_urgency:
                                top_urgency = urg
                                top_kin = np.array([rel_d[0], rel_d[1], r_ij, 1.0 - aoi_norm], dtype=np.float32)
                                if self.config.use_intent_kinematics and len(est_j.payload) >= 11:
                                    # Zero extra wire bytes: read sender waypoint/cargo/risk from cached 12D raw packet
                                    top_intent = np.array(
                                        [
                                            float(est_j.payload[8]),
                                            float(est_j.payload[9]),
                                            float(est_j.payload[4]),
                                            float(est_j.payload[10]),
                                        ],
                                        dtype=np.float32,
                                    )

                    if not in_comm_range:
                        continue

                    link_rel, link_rec = ch.link_model.get_observable_link_features(aid, o_aid, t_step)
                    rels.append(link_rel)

                    cand_masks[e_idx, i, j] = 1.0
                    cand_feats[e_idx, i, j] = np.array(
                        [r_ij, d_norm, aoi_norm, unc_j, link_rel, link_rec],
                        dtype=np.float32,
                    )

                mean_rel = float(np.mean(rels)) if rels else 1.0
                mean_aoi_arr[e_idx, i, 0] = agg["mean_aoi_norm"]
                mean_unc_arr[e_idx, i, 0] = agg["mean_uncertainty"]
                mean_rel_arr[e_idx, i, 0] = mean_rel

                if reencode_payloads:
                    raw_reencode_slots.append(
                        (e_idx, i, reencode_payloads, reencode_weights, float(agg.get("fresh_gate", 1.0)))
                    )

                base_parts = [
                    agg["aggregated_message"],
                    np.array(
                        [
                            agg["mean_aoi_norm"],
                            agg["mean_uncertainty"],
                            agg["has_valid_cache"],
                            mean_rel,
                        ],
                        dtype=np.float32,
                    ),
                ]
                if self.config.use_kinematic_fusion:
                    f_gate = float(agg.get("fresh_gate", 1.0)) if self.config.use_unnorm_freshness_gate else 1.0
                    if kin_weight_sum > 1e-6:
                        kin_mean = (kin_sum / kin_weight_sum) * f_gate
                        kin_top = top_kin * f_gate
                        kin_int = top_intent * f_gate
                    else:
                        kin_mean = np.zeros(4, dtype=np.float32)
                        kin_top = np.zeros(4, dtype=np.float32)
                        kin_int = np.zeros(4, dtype=np.float32)
                    base_parts.extend([kin_mean.astype(np.float32), kin_top.astype(np.float32)])
                    if self.config.use_intent_kinematics:
                        base_parts.append(kin_int.astype(np.float32))
                raw_comm_ctx[e_idx, i] = np.concatenate(base_parts)

        # Freshly re-encode cached compact raw features using CURRENT message_encoder parameters (zero drift)
        if self.config.cache_mode == "raw_reencode" and raw_reencode_slots:
            flat_raw = np.concatenate([np.stack(item[2], axis=0) for item in raw_reencode_slots], axis=0)
            with torch.no_grad():
                enc_flat = self.message_encoder.encode_raw(
                    torch.as_tensor(flat_raw, dtype=torch.float32, device=self.device)
                ).cpu().numpy()
            offset = 0
            k_cap = self.config.max_recipients
            for e_idx, i, payloads, weights, f_gate in raw_reencode_slots:
                k_cnt = len(payloads)
                embs = enc_flat[offset : offset + k_cnt]
                offset += k_cnt
                w_arr = np.asarray(weights, dtype=np.float32)
                gate = f_gate if self.config.use_unnorm_freshness_gate else 1.0
                if self.config.use_e2e_raw_comm_grad:
                    order = np.argsort(-w_arr)[:k_cap]
                    w_sel = w_arr[order]
                    w_norm = w_sel / (np.sum(w_sel) + 1e-8)
                    eff_w = (w_norm * gate).astype(np.float32)
                    cached_raw_slots[e_idx, i, : len(order)] = np.stack([payloads[idx] for idx in order], axis=0)
                    cached_raw_weights[e_idx, i, : len(order)] = eff_w
                    raw_comm_ctx[e_idx, i, : self.config.message_dim] = (
                        np.sum(embs[order] * eff_w[:, None], axis=0)
                    ).astype(np.float32)
                else:
                    w_norm = w_arr / (np.sum(w_arr) + 1e-8)
                    raw_comm_ctx[e_idx, i, : self.config.message_dim] = (
                        np.sum(embs * w_norm[:, None], axis=0) * gate
                    ).astype(np.float32)

        # Torch forward pass (batched over E*N)
        B = E * N
        obs_t = torch.as_tensor(norm_obs.reshape(B, -1), dtype=torch.float32, device=self.device)
        hid_t = torch.as_tensor(hidden_states.reshape(B, -1), dtype=torch.float32, device=self.device)
        delta_t = torch.as_tensor(delta_obs.reshape(B, 1), dtype=torch.float32, device=self.device)
        raw_ctx_t = torch.as_tensor(raw_comm_ctx.reshape(B, -1), dtype=torch.float32, device=self.device)
        cand_f_t = torch.as_tensor(cand_feats.reshape(B, N, 6), dtype=torch.float32, device=self.device)
        cand_m_t = torch.as_tensor(cand_masks.reshape(B, N), dtype=torch.float32, device=self.device)
        aoi_t = torch.as_tensor(mean_aoi_arr.reshape(B, 1), dtype=torch.float32, device=self.device)
        unc_t = torch.as_tensor(mean_unc_arr.reshape(B, 1), dtype=torch.float32, device=self.device)
        rel_t = torch.as_tensor(mean_rel_arr.reshape(B, 1), dtype=torch.float32, device=self.device)
        cd_t = torch.as_tensor(cooldown_arr.reshape(B, 1), dtype=torch.float32, device=self.device)
        tx_stale_t = torch.as_tensor(tx_staleness_arr.reshape(B, 1), dtype=torch.float32, device=self.device)
        sender_need_t = (
            self._compute_sender_need_torch(cand_f_t, cand_m_t, tx_stale_t)
            if self.config.use_sender_need_trigger
            else None
        )

        with torch.no_grad():
            latent, next_hid = self.temporal_encoder(obs_t, hid_t)
            risk_score, risk_unc, _ = self.risk_estimator(latent, obs_t)

            if self.config.enable_comm:
                ctx_proj = self.context_projector(raw_ctx_t)
                actor_inp = self._build_actor_input(latent, ctx_proj, risk_score, risk_unc)
                actions_t, action_lp_t = self.actor.act(actor_inp, deterministic=deterministic)

                gate_dec_t, gate_prob_t, gate_lp_t, _ = self.event_trigger(
                    latent, risk_score, risk_unc, delta_t, aoi_t, unc_t, rel_t, cd_t,
                    deterministic=deterministic,
                    sender_need_feats=sender_need_t,
                )
                k_dec_t, k_lp_t, rec_slots_t, rec_lp_t = self.router.sample_routing(
                    latent, cand_f_t, cand_m_t, deterministic=deterministic
                )
                if self.config.cache_mode == "raw_reencode":
                    messages_t = self._extract_raw_sender_features(obs_t, risk_score)
                elif (
                    self.config.cache_mode == "ema_target"
                    and self.target_temporal_encoder is not None
                    and self.target_message_encoder is not None
                ):
                    tgt_lat, _ = self.target_temporal_encoder(obs_t, hid_t)
                    messages_t = self.target_message_encoder(tgt_lat)
                else:
                    messages_t = self.message_encoder(latent)
            else:
                actor_inp = self._build_actor_input(latent, None, risk_score, risk_unc)
                actions_t, action_lp_t = self.actor.act(actor_inp, deterministic=deterministic)
                gate_dec_t = torch.zeros(B, 1, device=self.device)
                gate_prob_t = torch.zeros(B, 1, device=self.device)
                gate_lp_t = torch.zeros(B, 1, device=self.device)
                k_dec_t = torch.zeros(B, dtype=torch.int64, device=self.device)
                k_lp_t = torch.zeros(B, dtype=torch.float32, device=self.device)
                rec_slots_t = torch.full((B, self.config.max_recipients), -1, dtype=torch.int64, device=self.device)
                rec_lp_t = torch.zeros(B, dtype=torch.float32, device=self.device)
                messages_t = torch.zeros(B, self.config.message_dim, device=self.device)

            # Critic value V(s), V(o_i, s), or V(o_i)
            values_np = self._compute_critic_values_np(
                obs_t, state_batch, E, N, update_state_rms=update_norm
            )

        actions_np = actions_t.cpu().numpy().reshape(E, N, self.config.action_dim).astype(np.float32) * active_masks[..., None]
        action_lp_np = action_lp_t.cpu().numpy().reshape(E, N).astype(np.float32) * active_masks
        next_hid_np = next_hid.cpu().numpy().reshape(E, N, self.config.hidden_dim).astype(np.float32) * active_masks[..., None]
        gate_dec_np = gate_dec_t.cpu().numpy().reshape(E, N).astype(np.float32)
        gate_prob_np = gate_prob_t.cpu().numpy().reshape(E, N).astype(np.float32)
        gate_lp_np = gate_lp_t.cpu().numpy().reshape(E, N).astype(np.float32)
        k_dec_np = k_dec_t.cpu().numpy().reshape(E, N).astype(np.int64)
        k_lp_np = k_lp_t.cpu().numpy().reshape(E, N).astype(np.float32)
        rec_slots_np = rec_slots_t.cpu().numpy().reshape(E, N, self.config.max_recipients).astype(np.int64)
        rec_lp_np = rec_lp_t.cpu().numpy().reshape(E, N).astype(np.float32)
        messages_np = messages_t.cpu().numpy().reshape(E, N, self.config.message_dim).astype(np.float32)
        risk_np = risk_score.cpu().numpy().reshape(E, N).astype(np.float32)

        # Build per-env communication attempts & feed into channel simulator
        comm_decisions_list: List[Dict[str, Any]] = []
        bytes_per_msg = self.message_encoder.payload_bytes
        for e_idx, env in enumerate(env_list):
            aids = env.active_agent_ids
            slot_to_aid = {env.robots[aid].slot_idx: aid for aid in aids}
            tx_list: List[Dict[str, Any]] = []
            c_dec: Dict[str, Any] = {}

            for aid in aids:
                i = env.robots[aid].slot_idx
                should_send = bool(self.config.enable_comm and gate_dec_np[e_idx, i] > 0.5)
                recs: List[str] = []
                if should_send:
                    if self.config.broadcast_mode:
                        recs = [o for o in aids if o != aid]
                    else:
                        chosen_slots = [int(s) for s in rec_slots_np[e_idx, i] if s >= 0]
                        recs = [slot_to_aid[s] for s in chosen_slots if s in slot_to_aid and slot_to_aid[s] != aid]

                    if recs:
                        last_send_step[e_idx, i] = current_steps[e_idx]
                        rob_i = env.robots[aid]
                        state_sum = np.array(
                            [rob_i.pos[0], rob_i.pos[1], rob_i.vel[0], rob_i.vel[1]],
                            dtype=np.float32,
                        )
                        for rec_aid in recs:
                            tx_list.append(
                                {
                                    "sender": aid,
                                    "receiver": rec_aid,
                                    "payload": messages_np[e_idx, i],
                                    "state_summary": state_sum,
                                    "bytes": bytes_per_msg,
                                }
                            )
                    else:
                        should_send = False

                c_dec[aid] = {
                    "send": should_send,
                    "recipients": recs,
                    "bytes": bytes_per_msg if should_send else 0,
                    "gate_prob": float(gate_prob_np[e_idx, i]),
                    "k": int(k_dec_np[e_idx, i]),
                    "risk": float(risk_np[e_idx, i]),
                }

            comm_decisions_list.append(c_dec)

            # Advance channel simulator for step `current_steps[e_idx]` & deliver due packets into receiver caches
            pos_map = {aid: env.robots[aid].pos for aid in aids}
            delivered_by_recv, _ = channels[e_idx].step(
                current_step=current_steps[e_idx],
                transmissions=tx_list,
                agent_positions=pos_map,
                racks=env.layout.racks if env.layout else None,
            )
            for aid in aids:
                caches[e_idx].update(aid, delivered_by_recv.get(aid, []), current_step=current_steps[e_idx])

        return {
            "actions": actions_np,
            "action_log_probs": action_lp_np,
            "values": values_np,
            "next_hidden": next_hid_np,
            "gate_decisions": gate_dec_np,
            "gate_probs": gate_prob_np,
            "gate_log_probs": gate_lp_np,
            "k_decisions": k_dec_np,
            "k_log_probs": k_lp_np,
            "recipient_slots": rec_slots_np,
            "recipient_log_probs": rec_lp_np,
            "candidate_feats": cand_feats,
            "candidate_masks": cand_masks,
            "raw_comm_contexts": raw_comm_ctx,
            "cached_raw_slots": cached_raw_slots,
            "cached_raw_weights": cached_raw_weights,
            "tx_staleness": tx_staleness_arr,
            "delta_obs": delta_obs,
            "risk_scores": risk_np,
            "comm_decisions_list": comm_decisions_list,
            "norm_obs": norm_obs,
        }

    def compute_values(self, obs_batch: np.ndarray, state_batch: np.ndarray, active_masks: np.ndarray) -> np.ndarray:
        E, N, _ = obs_batch.shape
        with torch.no_grad():
            norm_obs = self.normalize_obs(obs_batch, update=False)
            obs_t = torch.as_tensor(norm_obs.reshape(E * N, -1), dtype=torch.float32, device=self.device)
            return self._compute_critic_values_np(obs_t, state_batch, E, N, update_state_rms=False) * active_masks

    def train_step(self, buffer: MaskedMultiAgentRolloutBuffer) -> Dict[str, float]:
        """
        Joint CTDE PPO update over movement, gate, adaptive K, recipient routing,
        centralized value critic, and auxiliary interaction-risk prediction.
        Exogenous channel transitions are NEVER in PPO ratios.
        """
        self.set_train_mode()
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        comm_losses: List[float] = []
        risk_losses: List[float] = []
        entropies: List[float] = []

        cfg = self.config
        if cfg.centralized_critic and cfg.critic_mode == "agent_plus_state" and cfg.normalize_obs:
            st_mean_t = torch.as_tensor(self.state_rms.mean, dtype=torch.float32, device=self.device)
            st_std_t = torch.sqrt(torch.as_tensor(self.state_rms.var, dtype=torch.float32, device=self.device) + 1e-8)
            st_clip = float(self.state_rms.clip)
        else:
            st_mean_t = st_std_t = None
            st_clip = 10.0
        for _ in range(cfg.ppo_epochs):
            for batch in buffer.get_generator(cfg.batch_size):
                obs = batch["obs"]
                states = batch["states"]
                actions = batch["actions"]
                old_action_lp = batch["old_action_log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]
                hidden = batch["hidden_states"]
                raw_ctx = batch["comm_contexts"]
                delta_obs = batch["delta_obs"]
                risk_targets = batch["risk_targets"]

                latent, _ = self.temporal_encoder(obs, hidden)
                risk_score, risk_unc, _ = self.risk_estimator(latent, obs)

                if cfg.enable_comm:
                    if (
                        cfg.use_e2e_raw_comm_grad
                        and cfg.cache_mode == "raw_reencode"
                        and "cached_raw_slots" in batch
                        and "cached_raw_weights" in batch
                    ):
                        cw = batch["cached_raw_weights"]
                        valid_rows = cw.sum(dim=-1) > 1e-7
                        raw_ctx_eff = raw_ctx.clone()
                        if valid_rows.any():
                            slots_v = batch["cached_raw_slots"][valid_rows]
                            enc_v = self.message_encoder.encode_raw(
                                slots_v.reshape(-1, slots_v.shape[-1])
                            ).reshape(slots_v.shape[0], slots_v.shape[1], cfg.message_dim)
                            raw_ctx_eff[valid_rows, : cfg.message_dim] = (enc_v * cw[valid_rows].unsqueeze(-1)).sum(dim=1)
                    else:
                        raw_ctx_eff = raw_ctx
                    ctx_proj = self.context_projector(raw_ctx_eff)
                else:
                    ctx_proj = None
                actor_inp = self._build_actor_input(latent, ctx_proj, risk_score, risk_unc)

                log_probs, entropy = self.actor.evaluate_actions(actor_inp, actions)
                ratios = torch.exp(log_probs - old_action_lp)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                actor_loss = policy_loss - cfg.entropy_coef * entropy.mean()

                # Auxiliary interaction-risk supervised loss
                if cfg.use_risk_estimator:
                    risk_loss = nn.functional.binary_cross_entropy(
                        torch.clamp(risk_score, 1e-4, 1.0 - 1e-4),
                        risk_targets,
                    )
                else:
                    risk_loss = torch.tensor(0.0, device=self.device)

                # Policy-controlled communication decisions (PPO clipped surrogate)
                comm_loss = torch.tensor(0.0, device=self.device)
                if cfg.enable_comm:
                    # Auxiliary kinematic/intent/risk reconstruction loss so message_encoder learns meaningful payloads
                    if cfg.cache_mode == "raw_reencode":
                        raw_sender_b = self._extract_raw_sender_features(obs, risk_score.detach())
                        encoded_msg = self.message_encoder.encode_raw(raw_sender_b)
                    else:
                        encoded_msg = self.message_encoder(latent.detach())
                    pred_aux = self.message_encoder.decode_aux(encoded_msg)
                    # obs indices: [0,1]=vel, [7]=cargo, [8,9]=rel_goal, [13,14]=rel_wp, plus risk_targets
                    aux_target = torch.cat(
                        [obs[:, [0, 1, 7, 8, 9, 13, 14]], risk_targets],
                        dim=-1,
                    )
                    msg_aux_loss = nn.functional.mse_loss(pred_aux, aux_target)
                    comm_loss = comm_loss + cfg.lambda_msg_aux * msg_aux_loss

                if cfg.enable_comm and (cfg.use_event_trigger or (cfg.use_adaptive_topk and not cfg.broadcast_mode)):
                    mean_aoi = raw_ctx[:, cfg.message_dim : cfg.message_dim + 1]
                    mean_unc = raw_ctx[:, cfg.message_dim + 1 : cfg.message_dim + 2]
                    mean_rel = raw_ctx[:, cfg.message_dim + 3 : cfg.message_dim + 4]
                    cd_ready = torch.ones_like(mean_aoi)
                    if cfg.use_sender_need_trigger and "candidate_feats" in batch and "candidate_masks" in batch:
                        tx_st = batch.get("tx_staleness", torch.ones_like(mean_aoi))
                        sender_need = self._compute_sender_need_torch(batch["candidate_feats"], batch["candidate_masks"], tx_st)
                    else:
                        sender_need = None

                    if cfg.use_event_trigger:
                        gate_lp, gate_ent, gate_probs = self.event_trigger.evaluate_actions(
                            latent.detach(), risk_score.detach(), risk_unc.detach(),
                            delta_obs, mean_aoi, mean_unc, mean_rel, cd_ready,
                            batch["gate_decisions"],
                            sender_need_feats=sender_need,
                            return_probs=True,
                        )
                        if cfg.use_risk_aware_trigger_obj:
                            r_det = risk_score.detach().squeeze(-1)
                            g_dec = batch["gate_decisions"]
                            # Decouple trigger credit from negative collision penalties when interaction risk is high
                            gate_adv = torch.where(
                                (g_dec > 0.5) & (r_det > 0.25),
                                torch.maximum(advantages, float(cfg.trigger_risk_adv_bonus) * r_det),
                                advantages,
                            )
                            gate_adv = torch.where(
                                (g_dec < 0.5) & (r_det > 0.35),
                                torch.minimum(gate_adv, -float(cfg.trigger_risk_adv_bonus) * r_det),
                                gate_adv,
                            )
                        else:
                            gate_adv = advantages
                        g_ratio = torch.exp(gate_lp - batch["old_gate_log_probs"])
                        g_s1 = g_ratio * gate_adv
                        g_s2 = torch.clamp(g_ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * gate_adv
                        comm_loss = comm_loss - torch.min(g_s1, g_s2).mean() - cfg.comm_entropy_coef * gate_ent.mean()
                        if cfg.use_lagrangian_rate_constraint and self.comm_dual_lambda > 0.0:
                            if sender_need is not None:
                                max_pr = sender_need[:, 0]
                            elif "candidate_feats" in batch and "candidate_masks" in batch:
                                max_pr = (batch["candidate_feats"][..., 0] * batch["candidate_masks"]).max(dim=-1).values
                            else:
                                max_pr = risk_score.detach().squeeze(-1)
                            risk_discount = torch.clamp(1.0 - float(cfg.rate_risk_exempt) * max_pr, min=0.2, max=1.0)
                            eff_rate = (gate_probs * risk_discount).mean()
                            excess_rate = torch.relu(eff_rate - float(cfg.target_comm_rate))
                            comm_loss = comm_loss + float(self.comm_dual_lambda) * excess_rate

                    if not cfg.broadcast_mode:
                        sent_mask = batch["gate_decisions"] if cfg.use_event_trigger else torch.ones_like(batch["gate_decisions"])
                        k_lp, k_ent, rec_lp, rec_ent = self.router.evaluate_routing(
                            latent.detach(),
                            batch["candidate_feats"],
                            batch["candidate_masks"],
                            batch["k_decisions"],
                            batch["recipient_slots"],
                        )
                        if cfg.use_adaptive_topk and sent_mask.sum() > 0:
                            k_ratio = torch.exp(k_lp - batch["old_k_log_probs"])
                            k_s1 = k_ratio * advantages * sent_mask
                            k_s2 = torch.clamp(k_ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantages * sent_mask
                            comm_loss = comm_loss - (torch.min(k_s1, k_s2).sum() / (sent_mask.sum() + 1e-6))
                            comm_loss = comm_loss - cfg.comm_entropy_coef * (k_ent * sent_mask).sum() / (sent_mask.sum() + 1e-6)

                        has_rec = ((batch["recipient_slots"][:, 0] >= 0).float()) * sent_mask
                        if has_rec.sum() > 0:
                            r_ratio = torch.exp(rec_lp - batch["old_recipient_log_probs"])
                            r_s1 = r_ratio * advantages * has_rec
                            r_s2 = torch.clamp(r_ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantages * has_rec
                            comm_loss = comm_loss - (torch.min(r_s1, r_s2).sum() / (has_rec.sum() + 1e-6))
                            comm_loss = comm_loss - cfg.comm_entropy_coef * (rec_ent * has_rec).sum() / (has_rec.sum() + 1e-6)

                total_actor_comm = actor_loss + cfg.lambda_risk_aux * risk_loss + comm_loss

                self.actor_optimizer.zero_grad()
                self.comm_optimizer.zero_grad()
                total_actor_comm.backward()
                nn.utils.clip_grad_norm_(
                    list(self.temporal_encoder.parameters())
                    + list(self.risk_estimator.parameters())
                    + list(self.context_projector.parameters())
                    + list(self.actor.parameters()),
                    cfg.max_grad_norm,
                )
                nn.utils.clip_grad_norm_(
                    list(self.event_trigger.parameters())
                    + list(self.router.parameters())
                    + list(self.message_encoder.parameters()),
                    cfg.max_grad_norm,
                )
                self.actor_optimizer.step()
                self.comm_optimizer.step()

                # Critic update (with optional agent-specific [obs_i, norm_state] & PPO value clipping)
                if cfg.centralized_critic and cfg.critic_mode == "agent_plus_state":
                    norm_st = (
                        torch.clamp((states - st_mean_t) / st_std_t, -st_clip, st_clip)
                        if st_mean_t is not None
                        else states
                    )
                    critic_inp = torch.cat([obs, norm_st], dim=-1)
                else:
                    critic_inp = states if cfg.centralized_critic else obs
                values = self.critic(critic_inp).squeeze(-1)
                if cfg.use_value_clip and "old_values" in batch:
                    old_vals = batch["old_values"]
                    if getattr(cfg, "value_clip_mode", "fixed") == "std_scaled":
                        v_clip = max(cfg.clip_param, float(returns.std().detach().clamp(min=1.0).item()) * cfg.clip_param)
                    else:
                        v_clip = cfg.clip_param
                    v_clipped = old_vals + torch.clamp(values - old_vals, -v_clip, v_clip)
                    v_loss_unclipped = (values - returns) ** 2
                    v_loss_clipped = (v_clipped - returns) ** 2
                    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    value_loss = 0.5 * ((values - returns) ** 2).mean()
                self.critic_optimizer.zero_grad()
                (cfg.value_loss_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()

                actor_losses.append(float(policy_loss.item()))
                critic_losses.append(float(value_loss.item()))
                comm_losses.append(float(comm_loss.item()))
                risk_losses.append(float(risk_loss.item()))
                entropies.append(float(entropy.mean().item()))

        # Update EMA target encoders once per PPO update when enabled
        if (
            cfg.cache_mode == "ema_target"
            and self.target_temporal_encoder is not None
            and self.target_message_encoder is not None
        ):
            tau = float(np.clip(cfg.ema_encoder_tau, 0.0, 1.0))
            with torch.no_grad():
                for tp, op in zip(self.target_temporal_encoder.parameters(), self.temporal_encoder.parameters()):
                    tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)
                for tp, op in zip(self.target_message_encoder.parameters(), self.message_encoder.parameters()):
                    tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

        # Compute explained variance over valid buffer entries
        m_valid = buffer.active_masks[: buffer.step].reshape(-1) > 0.5
        if np.any(m_valid):
            y_true = buffer.returns[: buffer.step].reshape(-1)[m_valid]
            y_pred = buffer.values[: buffer.step].reshape(-1)[m_valid]
            var_y = float(np.var(y_true))
            ev = float(1.0 - np.var(y_true - y_pred) / (var_y + 1e-8)) if var_y > 1e-8 else 0.0
        else:
            ev = 0.0

        metrics_out = {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "comm_loss": float(np.mean(comm_losses)) if comm_losses else 0.0,
            "risk_loss": float(np.mean(risk_losses)) if risk_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "explained_variance": ev,
        }
        for k, v in metrics_out.items():
            if not np.isfinite(v):
                raise FloatingPointError(f"Non-finite training metric detected in {self.name}: {k}={v}")
        return metrics_out

    @property
    def schema_version(self) -> str:
        """Canonical checkpoint schema identifier shared by training and runtime loaders."""
        is_v4 = (
            self.config.use_intent_kinematics
            or self.config.use_deep_context_projector
            or self.config.use_e2e_raw_comm_grad
            or self.config.use_sender_need_trigger
            or self.config.use_lagrangian_rate_constraint
        )
        if is_v4:
            return "r2c_mappo_v4"
        is_v3 = (
            self.config.use_unnorm_freshness_gate
            or self.config.use_kinematic_fusion
            or self.config.expose_risk_to_actor
            or self.config.cache_mode != "latent"
            or self.config.router_min_k_when_triggered > 0
            or self.config.use_residual_mlp
            or self.config.use_smooth_risk_urgency
            or self.config.critic_mode != "global"
            or self.config.use_value_clip
            or self.config.lr_schedule != "constant"
        )
        return "r2c_mappo_v3" if is_v3 else "r2c_mappo_v2"

    def save_checkpoint(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(
            {
                "schema_version": self.schema_version,
                "config": asdict(self.config),
                "obs_rms": self.obs_rms.state_dict(),
                "state_rms": self.state_rms.state_dict(),
                "temporal_encoder": self.temporal_encoder.state_dict(),
                "risk_estimator": self.risk_estimator.state_dict(),
                "event_trigger": self.event_trigger.state_dict(),
                "router": self.router.state_dict(),
                "message_encoder": self.message_encoder.state_dict(),
                "context_projector": self.context_projector.state_dict(),
                "target_temporal_encoder": self.target_temporal_encoder.state_dict() if self.target_temporal_encoder is not None else None,
                "target_message_encoder": self.target_message_encoder.state_dict() if self.target_message_encoder is not None else None,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "comm_optimizer": self.comm_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "rng_state": rng_state,
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "comm_dual_lambda": float(self.comm_dual_lambda),
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        device: torch.device = torch.device("cpu"),
        load_optimizers: bool = True,
        restore_rng: bool = False,
    ) -> R2CMAPPOPolicy:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = R2CConfig(**ckpt["config"])
        policy = cls(cfg, device=device)
        policy.obs_rms.load_state_dict(ckpt["obs_rms"])
        if ckpt.get("state_rms") is not None:
            policy.state_rms.load_state_dict(ckpt["state_rms"])
        policy.temporal_encoder.load_state_dict(ckpt["temporal_encoder"])
        policy.risk_estimator.load_state_dict(ckpt["risk_estimator"])
        policy.event_trigger.load_state_dict(ckpt["event_trigger"])
        policy.router.load_state_dict(ckpt["router"])
        policy.message_encoder.load_state_dict(ckpt["message_encoder"], strict=False)
        policy.context_projector.load_state_dict(ckpt["context_projector"])
        if policy.target_temporal_encoder is not None and ckpt.get("target_temporal_encoder"):
            policy.target_temporal_encoder.load_state_dict(ckpt["target_temporal_encoder"])
        if policy.target_message_encoder is not None and ckpt.get("target_message_encoder"):
            policy.target_message_encoder.load_state_dict(ckpt["target_message_encoder"], strict=False)
        policy.actor.load_state_dict(ckpt["actor"])
        policy.critic.load_state_dict(ckpt["critic"])
        if load_optimizers:
            policy.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
            try:
                policy.comm_optimizer.load_state_dict(ckpt["comm_optimizer"])
            except Exception:
                pass
            policy.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        if restore_rng and isinstance(ckpt.get("rng_state"), dict):
            rng = ckpt["rng_state"]
            try:
                if "python" in rng:
                    random.setstate(rng["python"])
                if "numpy" in rng:
                    np.random.set_state(rng["numpy"])
                if "torch_cpu" in rng:
                    torch.set_rng_state(rng["torch_cpu"].cpu())
                if torch.cuda.is_available() and rng.get("torch_cuda"):
                    torch.cuda.set_rng_state_all([t.cpu() for t in rng["torch_cuda"]])
            except Exception:
                pass
        policy.total_steps = int(ckpt.get("total_steps", 0))
        policy.total_episodes = int(ckpt.get("total_episodes", 0))
        if "comm_dual_lambda" in ckpt:
            policy.comm_dual_lambda = float(ckpt["comm_dual_lambda"])
        return policy
