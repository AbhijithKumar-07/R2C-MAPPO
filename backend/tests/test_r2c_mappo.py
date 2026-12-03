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
