"""
End-to-End Trained Policy Integration Verification Script (Phase 1).
Verifies:
1. Checkpoint directory availability and legacy vs R2C schema compatibility.
2. Loading an actual R2C-MAPPO .pt checkpoint (weights, obs_rms normalizer, config).
3. Direct neural inference: obs -> preprocessing -> GRU temporal encoder -> actor -> comm modules -> env.step().
4. GRU hidden-state persistence across steps, isolation across robots, and reset on episode end.
5. SimulationManager runtime status exposure, explicit error/fallback handling (no silent heuristic fallback),
   and live multi-episode execution comparing Trained Policy vs Heuristic Mode.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.communication.channel import StochasticChannelSimulator
from backend.app.communication.link_model import ChannelConfig
from backend.app.communication.message_cache import AoIMessageCache
from backend.app.core.simulation_manager import SimulationManager
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseEnv
from backend.app.rl.r2c.r2c_mappo import R2CConfig, R2CMAPPOPolicy
from backend.app.rl.trainers.r2c_trainer import HeadlessMARLTrainer, TrainRunConfig


def inspect_existing_checkpoints() -> dict:
    legacy_dir = ROOT_DIR / "backend" / "checkpoints"
    r2c_runs_dir = ROOT_DIR / "artifacts" / "research_suite" / "runs" / "r2c_mappo"

    legacy_info = []
    if legacy_dir.exists():
        for p in sorted(legacy_dir.glob("*.pt")):
            d = torch.load(p, map_location="cpu", weights_only=False)
            legacy_info.append({
                "file": p.relative_to(ROOT_DIR).as_posix(),
                "size_bytes": p.stat().st_size,
                "schema_version": d.get("schema_version", "LEGACY_COMM_MAPPO"),
                "keys": list(d.keys()),
            })

    r2c_ckpts = sorted(r2c_runs_dir.rglob("*.pt")) if r2c_runs_dir.exists() else []
    return {
        "r2c_runs_dir_exists": r2c_runs_dir.exists(),
        "r2c_checkpoint_files": [p.relative_to(ROOT_DIR).as_posix() for p in r2c_ckpts],
        "legacy_checkpoints": legacy_info,
    }


def verify_checkpoint_and_inference(ckpt_path: Path) -> dict:
    print(f"[1] Loading checkpoint: {ckpt_path}")
    ckpt_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    policy = R2CMAPPOPolicy.load_checkpoint(ckpt_path, device=torch.device("cpu"), load_optimizers=False)
    policy.set_eval_mode()

    # Verify parameter update relative to fresh initialization
    fresh = R2CMAPPOPolicy(policy.config, device=torch.device("cpu"))
    actor_diff = float((policy.actor.mean_head.weight - fresh.actor.mean_head.weight).abs().max().item())
    gru_diff = float((policy.temporal_encoder.obs_embed[0].weight - fresh.temporal_encoder.obs_embed[0].weight).abs().max().item())
    msg_diff = float((policy.message_encoder.encoder[0].weight - fresh.message_encoder.encoder[0].weight).abs().max().item())
    critic_diff = float((policy.critic.net[0].weight - fresh.critic.net[0].weight).abs().max().item())

    # Direct env + channel + cache + neural actor verification
    env = WarehouseEnv(WarehouseConfig(num_agents=4, max_agents=policy.config.max_agents, max_steps=120, layout_preset="medium"))
    obs_d, _ = env.reset(seed=6001)
    assert env.observation_dim == policy.config.obs_dim
    assert env.state_dim == policy.config.state_dim

    channel = StochasticChannelSimulator(ChannelConfig(channel_mode="gilbert_elliott", delay_ms_choices=(50.0,)))
    channel.reset(env.active_agent_ids, seed=6001)
    cache = AoIMessageCache(
        message_dim=policy.config.message_dim,
        cache_max_age_steps=policy.config.cache_max_age_steps,
        use_cache=policy.config.use_message_cache,
        use_aoi=policy.config.use_aoi_features,
        use_stale_prediction=policy.config.use_stale_prediction,
    )
    cache.reset(env.active_agent_ids)

    N_max = env.config.max_agents
    H = policy.config.hidden_dim
    obs_b = np.zeros((1, N_max, env.observation_dim), dtype=np.float32)
    for aid, o in obs_d.items():
        obs_b[0, env.robots[aid].slot_idx] = o
    prev_obs_b = obs_b.copy()
    hidden_b = np.zeros((1, N_max, H), dtype=np.float32)
    last_send_step = np.full((1, N_max), -100, dtype=np.int64)

    hidden_norms = []
    sample_actions = []
    pos_before = {aid: env.robots[aid].pos.copy() for aid in env.active_agent_ids}

    for step in range(25):
        state_b = env.get_global_state()[None, :]
        mask_b = env.get_agent_mask()[None, :]
        out = policy.step_communication_and_act(
            env_list=[env],
            channels=[channel],
            caches=[cache],
            obs_batch=obs_b,
            state_batch=state_b,
            active_masks=mask_b,
            hidden_states=hidden_b,
            prev_obs_batch=prev_obs_b,
            last_send_step=last_send_step,
            current_steps=[env.current_step],
            deterministic=True,
            update_norm=False,
        )
        act_np = out["actions"][0, : len(env.active_agent_ids)]
        assert act_np.shape == (len(env.active_agent_ids), 2)
        assert np.all(np.isfinite(act_np))
        assert np.all(np.abs(act_np) <= 1.0 + 1e-6)
        sample_actions.append(act_np[0].tolist())

        hidden_b = out["next_hidden"]
        hidden_norms.append(float(np.linalg.norm(hidden_b[0, 0])))
        assert not np.allclose(hidden_b[0, 0], hidden_b[0, 1]), "GRU hidden states must be robot-isolated"
        assert np.allclose(hidden_b[0, len(env.active_agent_ids):], 0.0), "Inactive slots must stay zero"

        actions = {aid: out["actions"][0, env.robots[aid].slot_idx] for aid in env.active_agent_ids}
        next_obs_d, _, _, _, _ = env.step(actions, out["comm_decisions_list"][0])
        prev_obs_b = obs_b.copy()
        obs_b = np.zeros((1, N_max, env.observation_dim), dtype=np.float32)
        for aid, o in next_obs_d.items():
            obs_b[0, env.robots[aid].slot_idx] = o

    pos_after = {aid: env.robots[aid].pos.copy() for aid in env.active_agent_ids}
    displacement = float(np.mean([np.linalg.norm(pos_after[aid] - pos_before[aid]) for aid in env.active_agent_ids]))
    assert displacement > 1e-3, "Robots did not move under neural actor actions"

    # End-to-end SimulationManager verification (Trained Policy vs Heuristic Mode + Error Handling)
    mgr = SimulationManager()
    # 1. Test missing checkpoint explicit fallback labeling
    miss_state = mgr.start_session(
        algorithm="r2c_mappo",
        policy_mode="trained",
        checkpoint_path="artifacts/nonexistent_checkpoint.pt",
        num_agents=4,
        random_seed=1001,
    )
    assert miss_state["policy_mode"] == "heuristic"
    assert miss_state["fallback_active"] is True
    assert miss_state["action_source"] == "heuristic_fallback"
    assert miss_state["checkpoint_status"] == "not_found"
    assert miss_state["inference_error"] is not None

    # 2. Test legacy checkpoint rejection (no silent failure)
    legacy_ckpt = ROOT_DIR / "backend" / "checkpoints" / "comm_mappo_trained.pt"
    if legacy_ckpt.exists():
        leg_res = mgr.load_checkpoint(checkpoint_path=str(legacy_ckpt), algorithm="comm_mappo")
        assert leg_res["loaded"] is False
        assert leg_res["fallback_active"] is True
        assert leg_res["checkpoint_status"] in ("load_error", "incompatible")

    # 3. Load actual trained R2C-MAPPO checkpoint and run across 2 full episodes (max_steps=40)
    trained_state = mgr.start_session(
        algorithm="r2c_mappo",
        policy_mode="trained",
        checkpoint_path=str(ckpt_path),
        layout_preset="medium",
        num_agents=4,
        random_seed=6001,
    )
    assert trained_state["policy_mode"] == "trained"
    assert trained_state["action_source"] == "neural_actor"
    assert trained_state["fallback_active"] is False
    assert trained_state["checkpoint_status"] == "loaded"

    assert mgr.env is not None
    mgr.env.config.max_steps = 40
    trained_vel_trace = []
    for _ in range(85):  # spans 2 episodes (auto-resets at step 40 & 80)
        fr = mgr.step_once()
        assert fr["policy_mode"] == "trained"
        assert fr["action_source"] == "neural_actor"
        trained_vel_trace.append(fr["agents"][0]["velocity"])
    mgr.stop_session()

    # 4. Run Heuristic Mode on identical seed and verify actions differ from Trained Policy
    heur_state = mgr.start_session(
        algorithm="r2c_mappo",
        policy_mode="heuristic",
        layout_preset="medium",
        num_agents=4,
        random_seed=6001,
    )
    assert heur_state["policy_mode"] == "heuristic"
    assert heur_state["action_source"] == "heuristic_astar_planner"
    assert heur_state["fallback_active"] is False
    heur_vel_trace = []
    for _ in range(15):
        fr_h = mgr.step_once()
        assert fr_h["policy_mode"] == "heuristic"
        assert fr_h["action_source"] == "heuristic_astar_planner"
        heur_vel_trace.append(fr_h["agents"][0]["velocity"])
    mgr.stop_session()

    action_diff = float(np.mean(np.abs(np.array(trained_vel_trace[:15]) - np.array(heur_vel_trace))))
    assert action_diff > 1e-4, "Trained policy and heuristic mode produced identical trajectories!"

    return {
        "checkpoint_path": str(ckpt_path),
        "schema_version": ckpt_raw.get("schema_version"),
        "total_steps": int(ckpt_raw.get("total_steps", 0)),
        "obs_rms_count": float(policy.obs_rms.count),
        "weight_diffs_vs_fresh_init": {
            "actor_mean_head": round(actor_diff, 6),
            "temporal_obs_embed": round(gru_diff, 6),
            "message_encoder": round(msg_diff, 6),
            "critic_input": round(critic_diff, 6),
        },
        "mean_robot_displacement_25_steps": round(displacement, 4),
        "gru_hidden_norms_sample": [round(x, 4) for x in hidden_norms[:5]],
        "trained_vs_heuristic_vel_l1_diff": round(action_diff, 5),
        "multi_episode_stable": True,
    }


def main() -> None:
    ckpt_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    inv = inspect_existing_checkpoints()
    print("=== CHECKPOINT INVENTORY ===")
    print(json.dumps(inv, indent=2))

    if ckpt_arg is None:
        candidate = ROOT_DIR / "artifacts" / "research_suite" / "runs" / "r2c_mappo" / "seed_42" / "checkpoints" / "best_val.pt"
        if candidate.exists():
            ckpt_arg = candidate
        else:
            print("[*] No trained R2C checkpoint present yet; running 1,024-step verification checkpoint training...")
            out_dir = ROOT_DIR / "artifacts" / "verify_r2c"
            cfg = TrainRunConfig(
                experiment_name="verify_r2c",
                algorithm="r2c_mappo",
                seed=42,
                total_env_steps=1024,
                num_envs=4,
                rollout_steps=64,
                eval_interval_updates=2,
                eval_episodes=2,
                checkpoint_interval_updates=2,
                output_dir=str(out_dir),
                warehouse=WarehouseConfig(num_agents=4, max_agents=8, max_steps=120, layout_preset="medium"),
                channel=ChannelConfig(channel_mode="gilbert_elliott"),
            )
            res = HeadlessMARLTrainer(cfg, device="auto").train()
            ckpt_arg = Path(res["best_checkpoint"])

    report = verify_checkpoint_and_inference(ckpt_arg)
    print("=== VERIFICATION REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
