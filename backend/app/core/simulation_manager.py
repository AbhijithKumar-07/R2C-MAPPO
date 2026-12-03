"""
Interactive Digital Twin Simulation Manager.
Runs the procedural headless WarehouseEnv + StochasticChannelSimulator + AoIMessageCache
with explicit policy mode selection:
- 'trained': decentralized neural inference from a loaded R2C-MAPPO / baseline .pt checkpoint
- 'heuristic': classical HeuristicAStarPlanner (never misrepresented as a trained neural model)
WebSocket streaming is strictly telemetry to the UI, completely separate from the simulated radio channel.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from backend.app.communication.channel import StochasticChannelSimulator
from backend.app.communication.link_model import ChannelConfig
from backend.app.communication.message_cache import AoIMessageCache
from backend.app.db.database import SessionLocal
from backend.app.db.models import ModelCheckpoint
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseEnv, WarehouseRewardConfig
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy
from backend.app.ws.connection_manager import ws_manager


ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent


class SimulationManager:
    """Manages active interactive simulation session, checkpoint inference, and 20 Hz UI telemetry."""

    def __init__(self):
        self.env: Optional[WarehouseEnv] = None
        self.channel: Optional[StochasticChannelSimulator] = None
        self.cache: Optional[AoIMessageCache] = None
        self.policy: Optional[R2CMAPPOPolicy] = None
        self.heuristic: HeuristicAStarPlanner = HeuristicAStarPlanner(comm_mode="none")

        self.algorithm_name: str = "r2c_mappo"
        self.policy_mode: str = "heuristic"  # "heuristic" | "trained"
        self.checkpoint_id: Optional[int] = None
        self.checkpoint_path: Optional[str] = None

        self.is_running: bool = False
        self.is_paused: bool = False
        self.speed_multiplier: float = 1.0
        self.fps: int = 20
        self.loop_task: Optional[asyncio.Task] = None

        self.hidden_b: Optional[np.ndarray] = None
        self.prev_obs_b: Optional[np.ndarray] = None
        self.last_send_step: Optional[np.ndarray] = None
        self.latest_agent_comm_meta: Dict[str, Dict[str, Any]] = {}

    def _resolve_checkpoint_path(
        self,
        checkpoint_id: Optional[int],
        checkpoint_path: Optional[str],
        algorithm: str,
    ) -> Optional[Path]:
        if checkpoint_path:
            p = Path(checkpoint_path)
            if not p.is_absolute():
                p = ROOT_DIR / p
            if p.exists():
                return p
        if checkpoint_id is not None:
            db = SessionLocal()
            try:
                rec = db.query(ModelCheckpoint).filter(ModelCheckpoint.id == checkpoint_id).first()
                if rec and rec.file_path:
                    p = Path(rec.file_path)
                    if p.exists():
                        return p
            finally:
                db.close()

        # Auto-discover best_val.pt for requested algorithm in artifacts/ if policy_mode == "trained"
        candidates = [
            ROOT_DIR / "artifacts" / "research_suite" / "runs" / algorithm / "seed_42" / "checkpoints" / "best_val.pt",
            ROOT_DIR / "artifacts" / "runs" / algorithm / "checkpoints" / "best_val.pt",
            ROOT_DIR / "artifacts" / "runs" / f"{algorithm}_curve_v2" / "checkpoints" / "best_val.pt",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def load_checkpoint(
        self,
        checkpoint_id: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        algorithm: Optional[str] = None,
    ) -> Dict[str, Any]:
        alg = algorithm or self.algorithm_name
        resolved = self._resolve_checkpoint_path(checkpoint_id, checkpoint_path, alg)
        if resolved is None or not resolved.exists():
            return {"loaded": False, "error": "Checkpoint file not found", "policy_mode": self.policy_mode}

        loaded = R2CMAPPOPolicy.load_checkpoint(resolved, load_optimizers=False)
        loaded.set_eval_mode()
        self.policy = loaded
        self.policy_mode = "trained"
        self.algorithm_name = loaded.name
        self.checkpoint_id = checkpoint_id
        self.checkpoint_path = str(resolved)
        if self.env is not None:
            self._init_policy_buffers()
        return {
            "loaded": True,
            "policy_mode": self.policy_mode,
            "algorithm": self.algorithm_name,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_path": self.checkpoint_path,
        }

    def _init_policy_buffers(self) -> None:
        if self.env is None:
            return
        N_max = self.env.config.max_agents
        H = self.policy.config.hidden_dim if self.policy is not None else 64
        self.hidden_b = np.zeros((1, N_max, H), dtype=np.float32)
        self.prev_obs_b = np.zeros((1, N_max, self.env.observation_dim), dtype=np.float32)
        for aid, rob in self.env.robots.items():
            if rob.last_obs is not None:
                self.prev_obs_b[0, rob.slot_idx] = rob.last_obs
        self.last_send_step = np.full((1, N_max), -100, dtype=np.int64)

    def start_session(
        self,
        algorithm: str = "r2c_mappo",
        num_agents: int = 4,
        num_targets: int = 4,
        num_obstacles: int = 2,
        num_dynamic_obstacles: int = 2,
        fps: int = 20,
        random_seed: int = 1001,
        policy_mode: str = "heuristic",
        checkpoint_id: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        layout_preset: str = "medium",
        channel_mode: str = "gilbert_elliott",
        packet_drop_prob: float = 0.05,
        delay_ms: float = 50.0,
    ) -> Dict[str, Any]:
        self.stop_session()

        wh_cfg = WarehouseConfig(
            num_agents=min(max(num_agents, 1), 8),
            max_agents=8,
            layout_mode="procedural",
            layout_preset=layout_preset,
            layout_seed=random_seed,
            vary_layout_each_episode=False,
            max_steps=5000,
            num_static_obstacles=num_obstacles,
            num_forklifts=num_dynamic_obstacles,
            enable_closures=True,
        )
        self.env = WarehouseEnv(config=wh_cfg, reward_config=WarehouseRewardConfig())
        self.env.reset(seed=random_seed, options={"layout_seed": random_seed, "num_agents": wh_cfg.num_agents})

        ch_cfg = ChannelConfig(
            channel_mode=channel_mode,
            packet_drop_prob=packet_drop_prob,
            delay_ms_choices=(delay_ms,),
            step_duration_ms=50.0,
            seed=random_seed,
        )
        self.channel = StochasticChannelSimulator(ch_cfg)
        self.channel.reset(self.env.active_agent_ids, seed=random_seed)

        self.algorithm_name = algorithm
        self.policy = None
        self.policy_mode = "heuristic"
        self.checkpoint_id = None
        self.checkpoint_path = None

        if policy_mode == "trained" or checkpoint_id is not None or checkpoint_path is not None:
            load_res = self.load_checkpoint(checkpoint_id, checkpoint_path, algorithm)
            if not load_res.get("loaded", False):
                self.policy_mode = "heuristic"

        msg_dim = self.policy.config.message_dim if self.policy is not None else 12
        max_age = self.policy.config.cache_max_age_steps if self.policy is not None else 10
        self.cache = AoIMessageCache(
            message_dim=msg_dim,
            cache_max_age_steps=max_age,
            step_duration_ms=50.0,
            use_cache=self.policy.config.use_message_cache if self.policy is not None else True,
            use_aoi=self.policy.config.use_aoi_features if self.policy is not None else True,
            use_stale_prediction=self.policy.config.use_stale_prediction if self.policy is not None else True,
        )
        self.cache.reset(self.env.active_agent_ids)
        self._init_policy_buffers()

        self.fps = fps
        self.is_running = True
        self.is_paused = False
        self.speed_multiplier = 1.0
        self.latest_agent_comm_meta.clear()

        try:
            loop = asyncio.get_running_loop()
            self.loop_task = loop.create_task(self._simulation_loop())
        except RuntimeError:
            self.loop_task = None

        return self.get_state()

    def stop_session(self) -> None:
        self.is_running = False
        if self.loop_task and not self.loop_task.done():
            self.loop_task.cancel()
            self.loop_task = None

    def pause_session(self) -> None:
        self.is_paused = True

    def resume_session(self) -> None:
        self.is_paused = False

    def step_once(self) -> Dict[str, Any]:
        if self.env is None or self.channel is None or self.cache is None:
            return {"error": "No active simulation"}

        N_max = self.env.config.max_agents
        obs_dim = self.env.observation_dim
        obs_b = np.zeros((1, N_max, obs_dim), dtype=np.float32)
        for aid in self.env.active_agent_ids:
            rob = self.env.robots[aid]
            if rob.last_obs is not None:
                obs_b[0, rob.slot_idx] = rob.last_obs

        if self.policy is not None and self.policy_mode == "trained":
            state_b = self.env.get_global_state()[None, :]
            mask_b = self.env.get_agent_mask()[None, :]
            if self.hidden_b is None or self.prev_obs_b is None or self.last_send_step is None:
                self._init_policy_buffers()
            step_out = self.policy.step_communication_and_act(
                env_list=[self.env],
                channels=[self.channel],
                caches=[self.cache],
                obs_batch=obs_b,
                state_batch=state_b,
                active_masks=mask_b,
                hidden_states=self.hidden_b,  # type: ignore[arg-type]
                prev_obs_batch=self.prev_obs_b,  # type: ignore[arg-type]
                last_send_step=self.last_send_step,  # type: ignore[arg-type]
                current_steps=[self.env.current_step],
                deterministic=True,
                update_norm=False,
            )
            self.hidden_b = step_out["next_hidden"]
            self.prev_obs_b = obs_b.copy()
            actions = {
                aid: step_out["actions"][0, self.env.robots[aid].slot_idx]
                for aid in self.env.active_agent_ids
            }
            comm_dec = step_out["comm_decisions_list"][0]
            for idx, aid in enumerate(self.env.active_agent_ids):
                slot = self.env.robots[aid].slot_idx
                raw_ctx = step_out["raw_comm_contexts"][0, slot]
                m_dim = self.policy.config.message_dim
                self.latest_agent_comm_meta[aid] = {
                    "gate_prob": float(comm_dec[aid].get("gate_prob", 0.0)),
                    "k": int(comm_dec[aid].get("k", 0)),
                    "risk": float(comm_dec[aid].get("risk", 0.0)),
                    "mean_aoi_ms": float(raw_ctx[m_dim] * self.policy.config.cache_max_age_steps * 50.0),
                    "mean_uncertainty": float(raw_ctx[m_dim + 1]),
                    "mean_link_rel": float(raw_ctx[m_dim + 3]),
                }
        else:
            actions, comm_dec = self.heuristic.select_actions(self.env)
            # Route optional heuristic comms through channel if enabled
            pos_map = {aid: self.env.robots[aid].pos for aid in self.env.active_agent_ids}
            deliv, _ = self.channel.step(
                self.env.current_step, [], pos_map, self.env.layout.racks if self.env.layout else None
            )
            for aid in self.env.active_agent_ids:
                self.cache.update(aid, deliv.get(aid, []), self.env.current_step)

        next_obs, _, terms, truncs, _ = self.env.step(actions, comm_dec)
        if any(terms.values()) or any(truncs.values()):
            # Automatically reset next procedural episode for continuous digital twin streaming
            next_seed = self.env.layout.seed + 1 if self.env.layout else 1001
            self.env.reset(seed=next_seed)
            self.channel.reset(self.env.active_agent_ids, seed=next_seed)
            self.cache.reset(self.env.active_agent_ids)
            self._init_policy_buffers()

        return self._build_frame()

    def _build_frame(self) -> Dict[str, Any]:
        assert self.env is not None and self.channel is not None
        snap = self.env.get_render_snapshot()
        ch_m = self.channel.metrics.to_dict()

        # Backward-compatible target array derived from generated stations
        targets = [
            {
                "id": idx,
                "station_id": st["id"],
                "station_type": st["station_type"],
                "label": st["label"],
                "position": st["position"],
                "radius": st["radius"],
                "is_covered": False,
                "required_agents": 1,
                "occupying_agents": [],
            }
            for idx, st in enumerate(snap.get("stations", []))
        ]

        # Build comm_links from channel recent events + link reliability
        pos_lookup = {ag["id"]: ag["position"] for ag in snap.get("agents", [])}
        comm_links: List[Dict[str, Any]] = []
        for ev in self.channel.recent_events:
            s_id, r_id = ev["sender"], ev["receiver"]
            if s_id in pos_lookup and r_id in pos_lookup:
                rel, _ = self.channel.link_model.get_observable_link_features(s_id, r_id, self.env.current_step)
                comm_links.append(
                    {
                        "sender": s_id,
                        "receiver": r_id,
                        "from": pos_lookup[s_id],
                        "to": pos_lookup[r_id],
                        "bytes": ev["bytes"],
                        "status": ev["status"],
                        "latency_ms": ev["latency_ms"],
                        "link_reliability": round(rel, 3),
                        "weight": ev.get("weight", 1.0),
                    }
                )

        # Attach per-agent R2C telemetry
        for ag in snap.get("agents", []):
            aid = ag["id"]
            meta = self.latest_agent_comm_meta.get(aid, {})
            ag["r2c"] = meta
            ag["decision"] = {
                "goal_vec": [0.0, 0.0],
                "repulse_vec": [0.0, 0.0],
                "net_force": ag["velocity"],
                "target_name": ag.get("mission", {}).get("pickup_station_id", "STATION"),
                "comm_gating_prob": meta.get("gate_prob", 0.0),
                "comm_recipient": ag["communication"]["recipients"][0] if ag["communication"]["recipients"] else None,
                "comm_top1_alpha": meta.get("risk", 0.0),
            }

        snap["world_bounds"] = float(max(snap["warehouse_width"], snap["warehouse_height"]) * 0.5)
        snap["all_targets_covered"] = False
        snap["targets"] = targets
        snap["comm_links"] = comm_links
        snap["policy_mode"] = self.policy_mode
        snap["algorithm"] = self.algorithm_name
        snap["checkpoint_path"] = self.checkpoint_path
        snap["channel_stats"] = ch_m
        snap["channel_events"] = list(self.channel.recent_events)
        return snap

    async def _simulation_loop(self) -> None:
        try:
            while self.is_running:
                if not self.is_paused and self.env:
                    frame = self.step_once()
                    await ws_manager.broadcast_json("simulation", frame)

                interval = (1.0 / max(self.fps, 1)) / max(self.speed_multiplier, 0.1)
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[SimulationManager] Loop error: {e}")

    def get_state(self) -> Dict[str, Any]:
        if self.env is None:
            return {
                "is_running": False,
                "is_paused": False,
                "current_step": 0,
                "max_steps": 5000,
                "algorithm": self.algorithm_name,
                "policy_mode": self.policy_mode,
                "checkpoint_id": self.checkpoint_id,
                "checkpoint_path": self.checkpoint_path,
                "layout_seed": 1001,
                "layout_preset": "medium",
                "num_agents": 0,
                "total_collisions": 0,
                "total_messages": 0,
                "total_bytes": 0,
                "completed_orders": 0,
                "all_targets_covered": False,
            }

        return {
            "is_running": self.is_running,
            "is_paused": self.is_paused,
            "current_step": self.env.current_step,
            "max_steps": self.env.config.max_steps,
            "algorithm": self.algorithm_name,
            "policy_mode": self.policy_mode,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_path": self.checkpoint_path,
            "layout_seed": self.env.layout.seed if self.env.layout else 1001,
            "layout_preset": self.env.layout.preset if self.env.layout else "medium",
            "num_agents": len(self.env.active_agent_ids),
            "total_collisions": self.env.total_collisions,
            "total_messages": self.env.total_attempted_messages,
            "total_bytes": self.env.total_attempted_bytes,
            "completed_orders": len(self.env.task_manager.completed_orders),
            "all_targets_covered": False,
        }


sim_manager = SimulationManager()
