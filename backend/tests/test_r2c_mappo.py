"""
Tests for Phases 6–8:
- Continuous-control R2C-MAPPO & all baseline presets
- MaskedMultiAgentRolloutBuffer & truncation bootstrapping
- Exact conditional log-prob & gradient flow through actor, trigger, adaptive Top-K router, and risk head
- Checkpoint save/load round-trip deterministic inference
- Variable fleet sizes with shared policy & active masks
- HeadlessMARLTrainer end-to-end training & evaluation smoke test
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.evaluation.suite import evaluate_policy_episodes
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner
from backend.app.rl.r2c.r2c_mappo import R2CConfig, R2CMAPPOPolicy
from backend.app.rl.trainers.r2c_trainer import HeadlessMARLTrainer, TrainRunConfig


@pytest.mark.parametrize(
    "alg",
    [
        "ippo",
        "mappo",
        "dense_mappo",
        "ic3net_mappo",
        "tarmac_mappo",
        "tgn_apc_mappo",
        "ma_dyrolt_mappo",
        "r2c_mappo",
    ],
)
def test_all_algorithm_presets_train_and_eval_smoke(tmp_path: Path, alg: str):
    cfg = TrainRunConfig(
        experiment_name=f"smoke_{alg}",
        algorithm=alg,
        seed=42,
        total_env_steps=64,
        num_envs=2,
        rollout_steps=16,
        eval_interval_updates=2,
        eval_episodes=2,
        checkpoint_interval_updates=2,
        output_dir=str(tmp_path / alg),
        warehouse=WarehouseConfig(num_agents=3, max_agents=4, max_steps=30, layout_preset="small"),
        channel=ChannelConfig(channel_mode="bernoulli", packet_drop_prob=0.1, delay_ms_choices=(0.0, 50.0)),
    )
    trainer = HeadlessMARLTrainer(cfg)
    result = trainer.train()
    assert result["total_env_steps"] >= 64
    assert Path(result["latest_checkpoint"]).exists()
    assert Path(result["best_checkpoint"]).exists()
    assert len(result["history"]) >= 1
    for k in ("actor_loss", "critic_loss", "entropy"):
        assert np.isfinite(result["history"][-1][k])


def test_r2c_gradient_flow_and_ablation_flags(tmp_path: Path):
    cfg = TrainRunConfig(
        experiment_name="grad_check",
        algorithm="r2c_mappo",
        seed=7,
        total_env_steps=64,
        num_envs=2,
        rollout_steps=32,
        eval_interval_updates=10,
        checkpoint_interval_updates=10,
        output_dir=str(tmp_path / "grad"),
        warehouse=WarehouseConfig(num_agents=4, max_agents=6, max_steps=32),
        channel=ChannelConfig(channel_mode="gilbert_elliott", delay_ms_choices=(50.0,)),
    )
    trainer = HeadlessMARLTrainer(cfg)
    # Snapshot initial parameters across all 5 components
    init_actor = trainer.policy.actor.mean_head.weight.clone().detach()
    init_gate = trainer.policy.event_trigger.net[-1].weight.clone().detach()
    init_router = trainer.policy.router.pair_scorer[-1].weight.clone().detach()
    init_risk = trainer.policy.risk_estimator.net[-1].weight.clone().detach()
    init_msg_enc = trainer.policy.message_encoder.encoder[0].weight.clone().detach()
    init_critic = trainer.policy.critic.net[-1].weight.clone().detach()

    trainer.train()

    assert not torch.allclose(init_actor, trainer.policy.actor.mean_head.weight)
    assert not torch.allclose(init_critic, trainer.policy.critic.net[-1].weight)
    assert not torch.allclose(init_risk, trainer.policy.risk_estimator.net[-1].weight)
    # Gate, router, and message_encoder weights update whenever valid candidate/gate transitions occur
    assert not torch.allclose(init_gate, trainer.policy.event_trigger.net[-1].weight)
    assert not torch.allclose(init_router, trainer.policy.router.pair_scorer[-1].weight)
    assert not torch.allclose(init_msg_enc, trainer.policy.message_encoder.encoder[0].weight)


def test_checkpoint_roundtrip_deterministic_inference_and_variable_fleet(tmp_path: Path):
    wh_cfg = WarehouseConfig(num_agents=4, max_agents=8, max_steps=25)
    run_cfg = TrainRunConfig(
        experiment_name="ckpt_roundtrip",
        algorithm="r2c_mappo",
        seed=11,
        total_env_steps=32,
        num_envs=2,
        rollout_steps=16,
        eval_interval_updates=1,
        eval_episodes=2,
        output_dir=str(tmp_path / "ckpt"),
        warehouse=wh_cfg,
    )
    trainer = HeadlessMARLTrainer(run_cfg)
    res = trainer.train()
    ckpt_path = Path(res["best_checkpoint"])

    reloaded = R2CMAPPOPolicy.load_checkpoint(ckpt_path, load_optimizers=False)

    # Evaluate on variable fleet sizes (2 and 6) before & after reload with exact same seed
    for n_agents in (2, 6):
        eval_wh = WarehouseConfig(num_agents=n_agents, max_agents=8, max_steps=20)
        out1 = evaluate_policy_episodes(
            trainer.policy, eval_wh, WarehouseRewardConfig(), ChannelConfig(), seeds=[6001], deterministic=True
        )
        out2 = evaluate_policy_episodes(
            reloaded, eval_wh, WarehouseRewardConfig(), ChannelConfig(), seeds=[6001], deterministic=True
        )
        assert out1["mean_return"] == pytest.approx(out2["mean_return"])
        assert out1["mean_attempted_messages"] == pytest.approx(out2["mean_attempted_messages"])


def test_heuristic_astar_planner_evaluation():
    wh_cfg = WarehouseConfig(num_agents=3, max_agents=6, max_steps=60, layout_preset="small")
    res = evaluate_policy_episodes(
        policy=None,
        warehouse_config=wh_cfg,
        reward_config=WarehouseRewardConfig(),
        channel_config=ChannelConfig(),
        seeds=[6001, 6002],
        deterministic=True,
        heuristic=HeuristicAStarPlanner(comm_mode="none"),
    )
    assert res["num_episodes"] == 2
    assert np.isfinite(res["mean_return"])


def test_gru_hidden_state_persistence_isolation_and_reset():
    from backend.app.core.simulation_manager import SimulationManager

    mgr = SimulationManager()
    mgr.start_session(algorithm="r2c_mappo", num_agents=3, layout_preset="small", random_seed=1001, policy_mode="heuristic")
    # Build and attach a fresh R2C policy directly to test SimulationManager's GRU state management
    assert mgr.env is not None
    cfg = R2CConfig.preset("r2c_mappo", mgr.env.observation_dim, mgr.env.state_dim, mgr.env.config.max_agents)
    pol = R2CMAPPOPolicy(cfg)
    pol.set_eval_mode()
    mgr.policy = pol
    mgr.policy_mode = "trained"
    mgr.action_source = "neural_actor"
    mgr._init_policy_buffers()

    assert mgr.hidden_b is not None
    assert np.allclose(mgr.hidden_b, 0.0)

    # Step 1: hidden states for active robots update away from 0, inactive slots stay 0
    mgr.step_once()
    h1 = mgr.hidden_b.copy()
    assert np.linalg.norm(h1[0, 0]) > 0.0
    assert np.linalg.norm(h1[0, 1]) > 0.0
    assert np.allclose(h1[0, 3:], 0.0)  # inactive padded slots remain 0
    # Different robots have distinct hidden states
    assert not np.allclose(h1[0, 0], h1[0, 1])

    # Step 2: hidden states continue evolving (NOT reset every frame)
    mgr.step_once()
    h2 = mgr.hidden_b.copy()
    assert not np.allclose(h1[0, :3], h2[0, :3])

    # Force episode truncation on next step -> hidden state must reset to zero
    mgr.env.current_step = mgr.env.config.max_steps - 1
    mgr.step_once()
    assert np.allclose(mgr.hidden_b, 0.0)
    mgr.stop_session()


def test_r2c_v3_modules_monotonic_risk_min_k_and_digital_twin_compatibility(tmp_path: Path):
    from backend.app.core.simulation_manager import SimulationManager
    from backend.app.rl.r2c.event_trigger import RiskInfoEventTrigger
    from backend.app.rl.r2c.recipient_router import ReliabilityAwareAdaptiveRouter

    # 1. Risk-prior trigger monotonicity (higher risk -> strictly higher gate probability)
    trig = RiskInfoEventTrigger(hidden_dim=16, risk_prior_coef=2.0, risk_prior_ref=0.25)
    lat = torch.zeros(2, 16)
    z1 = torch.zeros(2, 1)
    low_high_risk = torch.tensor([[0.05], [0.85]])
    _, probs, _, _ = trig(lat, low_high_risk, z1, z1, z1, z1, z1 + 1.0, z1 + 1.0, deterministic=True)
    assert probs[1].item() > probs[0].item()

    # 2. Adaptive router with min_k_when_triggered=1 never outputs K=0 when peers are available
    router = ReliabilityAwareAdaptiveRouter(hidden_dim=16, max_recipients=3, use_adaptive_topk=True, min_k_when_triggered=1)
    c_feats = torch.zeros(4, 5, 6)
    c_masks = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    k_dec, _, rec_slots, _ = router.sample_routing(torch.zeros(4, 16), c_feats, c_masks, deterministic=False)
    assert int(k_dec[0].item()) >= 1 and int(rec_slots[0, 0].item()) >= 0
    assert int(k_dec[1].item()) >= 1 and int(rec_slots[1, 0].item()) >= 0
    assert int(k_dec[2].item()) == 1
    assert int(k_dec[3].item()) == 0

    # 3. End-to-end v3 flags smoke train (raw_reencode + kinematic_fusion + residual_mlp + risk_actor + vclip + cosine)
    cfg_v3 = TrainRunConfig(
        experiment_name="v3_smoke",
        algorithm="r2c_mappo",
        seed=42,
        total_env_steps=64,
        num_envs=2,
        rollout_steps=16,
        eval_interval_updates=2,
        eval_episodes=1,
        checkpoint_interval_updates=2,
        output_dir=str(tmp_path / "v3"),
        warehouse=WarehouseConfig(num_agents=3, max_agents=8, max_steps=30, layout_preset="small"),
        channel=ChannelConfig(channel_mode="gilbert_elliott", delay_ms_choices=(50.0,)),
        r2c_overrides={
            "cache_decay_alpha": 0.35,
            "use_unnorm_freshness_gate": True,
            "cache_mode": "raw_reencode",
            "use_kinematic_fusion": True,
            "cache_max_age_steps": 5,
            "trigger_risk_prior_coef": 1.5,
            "use_risk_aware_trigger_obj": True,
            "router_min_k_when_triggered": 1,
            "expose_risk_to_actor": True,
            "use_temporal_gru": False,
            "use_residual_mlp": True,
            "use_value_clip": True,
            "lr_schedule": "cosine",
        },
    )
    tr = HeadlessMARLTrainer(cfg_v3).train()
    v3_ckpt = Path(tr["best_checkpoint"])
    reloaded = R2CMAPPOPolicy.load_checkpoint(v3_ckpt, load_optimizers=False)
    assert reloaded.config.use_kinematic_fusion is True
    assert reloaded.config.cache_mode == "raw_reencode"

    # 4. Digital Twin loads v3 (and existing v2) checkpoints cleanly without heuristic fallback
    mgr = SimulationManager()
    st_v3 = mgr.start_session(
        algorithm="r2c_mappo",
        num_agents=3,
        layout_preset="small",
        random_seed=1001,
        policy_mode="trained",
        checkpoint_path=str(v3_ckpt),
    )
    assert st_v3["checkpoint_status"] == "loaded"
    assert st_v3["action_source"] == "neural_actor"
    assert st_v3["fallback_active"] is False
    assert st_v3["loaded_model_metadata"]["schema_version"] == "r2c_mappo_v3"
    frame_v3 = mgr.step_once()
    assert frame_v3["action_source"] == "neural_actor" and frame_v3["fallback_active"] is False
    mgr.stop_session()

    # Verify untouched v2 checkpoint compatibility if present in workspace
    v2_ckpt = Path("artifacts/research_suite/runs_250k/r2c_mappo/seed_42/checkpoints/best_val.pt")
    if v2_ckpt.exists():
        st_v2 = mgr.start_session(
            algorithm="r2c_mappo",
            num_agents=4,
            layout_preset="medium",
            random_seed=1001,
            policy_mode="trained",
            checkpoint_path=str(v2_ckpt),
        )
        assert st_v2["checkpoint_status"] == "loaded"
        assert st_v2["action_source"] == "neural_actor"
        assert st_v2["fallback_active"] is False
        assert st_v2["loaded_model_metadata"]["schema_version"] == "r2c_mappo_v2"
        mgr.step_once()
        mgr.stop_session()


def test_smooth_risk_urgency_avoids_negative_zscore_saturation_and_sim_checks_state_dim(tmp_path):
    """Smooth urgency preserves monotonic danger sensitivity on z-scored inputs and SimManager checks state_dim."""
    from backend.app.rl.r2c.risk_estimator import extract_local_risk_features
    from backend.app.core.simulation_manager import SimulationManager

    z_obs = torch.zeros(3, 30, dtype=torch.float32)
    z_obs[0, -4] = -2.0  # very close mate (2 sigma below mean)
    z_obs[1, -4] = -0.3  # moderately close
    z_obs[2, -4] = 1.5   # safe / far
    z_obs[:, -2] = 2.0

    v2_feats = extract_local_risk_features(z_obs, smooth_urgency=False)
    v3_feats = extract_local_risk_features(z_obs, smooth_urgency=True)
    # v2 clamps both negative z-scores identically to urgency=1.0
    assert torch.isclose(v2_feats[0, -1], torch.tensor(1.0))
    assert torch.isclose(v2_feats[1, -1], torch.tensor(1.0))
    # v3 preserves strictly monotonic ordering across negative z-scores
    assert v3_feats[0, -1] > v3_feats[1, -1] > v3_feats[2, -1]

    # Verify SimulationManager rejects centralized-critic checkpoint with mismatched state_dim
    bad_cfg = R2CConfig.preset("r2c_mappo", obs_dim=47, state_dim=999, max_agents=8)
    bad_policy = R2CMAPPOPolicy(bad_cfg)
    bad_ckpt = tmp_path / "mismatch_state.pt"
    bad_policy.save_checkpoint(bad_ckpt)

    mgr = SimulationManager()
    status = mgr.start_session(
        algorithm="r2c_mappo",
        num_agents=4,
        layout_preset="medium",
        random_seed=42,
        policy_mode="trained",
        checkpoint_path=str(bad_ckpt),
    )
    assert status["fallback_active"] is True
    assert status["checkpoint_status"] == "incompatible"
    assert "state_dim" in (status.get("inference_error") or "")
    mgr.stop_session()

    # Verify canonical r2c_mappo_v3 preset matches validated E7b_gru_stability configuration
    v3_preset = R2CConfig.preset("r2c_mappo_v3", obs_dim=47, state_dim=88, max_agents=8)
    assert v3_preset.cache_mode == "raw_reencode"
    assert v3_preset.use_unnorm_freshness_gate is True
    assert v3_preset.use_kinematic_fusion is True
    assert v3_preset.use_temporal_gru is True
    assert v3_preset.use_value_clip is True
    assert v3_preset.value_clip_mode == "fixed"
    assert v3_preset.trigger_eval_threshold == 0.24
    assert v3_preset.lr_schedule == "cosine"
    v31_preset = R2CConfig.preset("r2c_mappo_v3_1", obs_dim=47, state_dim=88, max_agents=8)
    assert v31_preset.value_clip_mode == "std_scaled" and v31_preset.trigger_eval_threshold == 0.65
    v32_preset = R2CConfig.preset("r2c_mappo_v3_2", obs_dim=47, state_dim=88, max_agents=8)
    assert (
        v32_preset.value_clip_mode == "std_scaled"
        and v32_preset.use_smooth_risk_urgency is True
        and v32_preset.trigger_risk_prior_coef == 2.2
        and v32_preset.trigger_risk_prior_ref == 0.55
        and v32_preset.comm_entropy_coef == 0.002
        and v32_preset.trigger_eval_threshold == 0.60
    )
    # Verify v2 preset remains untouched
    v2_preset = R2CConfig.preset("r2c_mappo", obs_dim=47, state_dim=88, max_agents=8)
    assert v2_preset.cache_mode == "latent" and v2_preset.lr_schedule == "constant"


def test_agent_plus_state_critic_per_agent_values_and_checkpoint_roundtrip(tmp_path):
    """Verify critic_mode='agent_plus_state' produces distinct per-agent values and roundtrips state_rms."""
    cfg = R2CConfig.preset("r2c_mappo_v3", obs_dim=47, state_dim=88, max_agents=8)
    cfg.critic_mode = "agent_plus_state"
    policy = R2CMAPPOPolicy(cfg)

    rng = np.random.default_rng(7)
    obs = rng.normal(size=(2, 8, 47)).astype(np.float32)
    state = rng.normal(size=(2, 88)).astype(np.float32)
    masks = np.zeros((2, 8), dtype=np.float32)
    masks[:, :4] = 1.0

    # Update state_rms & obs_rms cleanly
    policy.normalize_obs(obs, update=True, active_mask=masks)
    policy.normalize_state(state, update=True)
    vals = policy.compute_values(obs, state, masks)
    assert vals.shape == (2, 8)
    # Active slots 0..3 must have distinct per-agent values; padded slots 4..7 must be masked to 0.0
    assert not np.allclose(vals[0, 0], vals[0, 1])
    assert np.allclose(vals[:, 4:], 0.0)

    ckpt_path = tmp_path / "agent_state_v3.pt"
    policy.save_checkpoint(ckpt_path)
    reloaded = R2CMAPPOPolicy.load_checkpoint(ckpt_path)
    assert np.allclose(reloaded.state_rms.mean, policy.state_rms.mean)
    vals_re = reloaded.compute_values(obs, state, masks)
    assert np.allclose(vals, vals_re, atol=1e-5)


def test_r2c_mappo_v4_e2e_intent_lagrangian_and_sim_parity(tmp_path: Path):
    """Verify R2C-MAPPO v4 preset, sender-need trigger, E2E raw_encoder grads, Lagrangian dual update, and Digital Twin parity."""
    from backend.app.core.simulation_manager import SimulationManager

    v4_cfg = R2CConfig.preset("r2c_mappo_v4", obs_dim=47, state_dim=88, max_agents=8)
    assert v4_cfg.comm_context_dim == 16
    assert v4_cfg.use_intent_kinematics is True
    assert v4_cfg.use_e2e_raw_comm_grad is True
    assert v4_cfg.use_sender_need_trigger is True
    assert v4_cfg.use_lagrangian_rate_constraint is True

    pol = R2CMAPPOPolicy(v4_cfg)
    assert pol.raw_comm_context_dim == 28  # 12 msg + 4 AoI/rel + 12 intent kinematics
    assert pol.event_trigger.trigger_extra_dim == 10

    init_lam = pol.comm_dual_lambda
    assert pol.update_dual_rate(0.40) > init_lam
    high_lam = pol.comm_dual_lambda
    assert pol.update_dual_rate(0.01) < high_lam

    cfg_v4 = TrainRunConfig(
        experiment_name="v4_smoke",
        algorithm="r2c_mappo_v4",
        seed=42,
        total_env_steps=96,
        num_envs=2,
        rollout_steps=24,
        eval_interval_updates=2,
        eval_episodes=1,
        checkpoint_interval_updates=2,
        output_dir=str(tmp_path / "v4"),
        warehouse=WarehouseConfig(num_agents=3, max_agents=8, max_steps=30, layout_preset="small"),
        channel=ChannelConfig(channel_mode="gilbert_elliott", delay_ms_choices=(0.0, 50.0)),
    )
    trainer = HeadlessMARLTrainer(cfg_v4)
    tr = trainer.train()
    assert "comm_dual_lambda" in tr["history"][-1]
    v4_ckpt = Path(tr["best_checkpoint"])
    raw_ckpt = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
    assert raw_ckpt["schema_version"] == "r2c_mappo_v4"

    reloaded = R2CMAPPOPolicy.load_checkpoint(v4_ckpt, load_optimizers=False)
    assert reloaded.config.algorithm_name == "r2c_mappo_v4"

    mgr = SimulationManager()
    st_v4 = mgr.start_session(
        algorithm="r2c_mappo_v4",
        num_agents=3,
        layout_preset="small",
        random_seed=1001,
        policy_mode="trained",
        checkpoint_path=str(v4_ckpt),
    )
    assert st_v4["checkpoint_status"] == "loaded"
    assert st_v4["action_source"] == "neural_actor"
    assert st_v4["fallback_active"] is False
    assert st_v4["loaded_model_metadata"]["schema_version"] == "r2c_mappo_v4"
    frame = mgr.step_once()
    assert frame["action_source"] == "neural_actor" and frame["fallback_active"] is False
    mgr.stop_session()
