"""
Unit and integration tests for Phase 5:
Proposed Communication-Aware MAPPO (Comm-MAPPO) and QMIX baseline.
Validates joint CTDE optimization, learnable gating, attention routing,
monotonic value mixing, ablations, and checkpoint recovery.
"""

from pathlib import Path
import numpy as np
import torch
import pytest

from backend.app.rl.algorithms.comm_mappo import CommunicationAwareMAPPO
from backend.app.rl.algorithms.qmix import QMIX, QMixer
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer
from backend.app.envs.wrappers import CooperativeWorldParallelEnv
from backend.app.envs.cooperative_world import WorldConfig


def test_comm_mappo_initialization_and_action_selection():
    num_agents = 3
    obs_dim = 14
    state_dim = 30
    action_dim = 5
    feature_dim = 32
    message_dim = 8

    comm_mappo = CommunicationAwareMAPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        feature_dim=feature_dim,
        message_dim=message_dim,
        top_k=1,
        enable_gate=True,
        enable_cost_penalty=True
    )

    observations = {
        f"agent_{i}": np.random.randn(obs_dim).astype(np.float32)
        for i in range(num_agents)
    }
    delta_obs = {f"agent_{i}": float(np.random.rand()) for i in range(num_agents)}
    coord_features = {f"agent_{i}": np.random.randn(3).astype(np.float32) for i in range(num_agents)}
    global_state = np.random.randn(state_dim).astype(np.float32)

    output = comm_mappo.select_actions(
        observations=observations,
        delta_obs=delta_obs,
        coord_features=coord_features,
        state=global_state,
        deterministic=False
    )

    assert "actions" in output
    assert "log_probs" in output
    assert "values" in output
    assert "gate_decisions" in output
    assert "gate_probs" in output
    assert "comm_decisions" in output
    assert "routing_events" in output

    assert len(output["actions"]) == num_agents
    assert len(output["gate_probs"]) == num_agents
    for aid, prob in output["gate_probs"].items():
        assert 0.0 <= prob <= 1.0


def test_comm_mappo_training_step():
    num_agents = 2
    obs_dim = 10
    state_dim = 20
    action_dim = 4
    buffer_size = 8

    comm_mappo = CommunicationAwareMAPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        feature_dim=32,
        message_dim=4,
        ppo_epochs=2,
        batch_size=8
    )

    buffer = MultiAgentRolloutBuffer(buffer_size, num_agents, obs_dim, state_dim)
    for _ in range(buffer_size):
        obs = np.random.randn(num_agents, obs_dim).astype(np.float32)
        state = np.random.randn(state_dim).astype(np.float32)
        actions = np.random.randint(0, action_dim, size=num_agents)
        log_probs = np.random.randn(num_agents).astype(np.float32)
        rewards = np.ones(num_agents, dtype=np.float32)
        dones = np.zeros(num_agents, dtype=np.float32)
        values = np.ones(num_agents, dtype=np.float32) * 0.5
        buffer.insert(obs, state, actions, log_probs, rewards, dones, values)

    buffer.compute_gae(np.zeros(num_agents), np.zeros(num_agents))

    losses = comm_mappo.train_step(buffer)
    assert "actor_loss" in losses
    assert "critic_loss" in losses
    assert "gate_loss" in losses
    assert "entropy" in losses
    assert np.isfinite(losses["actor_loss"])
    assert np.isfinite(losses["critic_loss"])
    assert np.isfinite(losses["gate_loss"])


def test_comm_mappo_ablations():
    """Validates the 5 research ablation variants."""
    obs_dim = 10
    state_dim = 20
    action_dim = 4
    num_agents = 2

    # Variant A: No communication gate (broadcast continuous)
    model_a = CommunicationAwareMAPPO(num_agents, obs_dim, state_dim, action_dim, enable_gate=False, broadcast_mode=True)
    obs = {f"agent_{i}": np.random.randn(obs_dim).astype(np.float32) for i in range(num_agents)}
    out_a = model_a.select_actions(obs)
    # With gate disabled, all agents transmit
    assert all(out_a["gate_decisions"].values())

    # Variant B: Gate only, no cost penalty
    model_b = CommunicationAwareMAPPO(num_agents, obs_dim, state_dim, action_dim, enable_gate=True, enable_cost_penalty=False)
    assert model_b.cost_evaluator.lambda_msg == 0.0

    # Variant C: Gate + cost penalty
    model_c = CommunicationAwareMAPPO(num_agents, obs_dim, state_dim, action_dim, enable_gate=True, enable_cost_penalty=True, lambda_msg=0.05)
    assert model_c.cost_evaluator.lambda_msg == 0.05

    # Variant D: Selective Top-1 routing
    model_d = CommunicationAwareMAPPO(num_agents=3, obs_dim=obs_dim, state_dim=state_dim, action_dim=action_dim, top_k=1, broadcast_mode=False)
    assert model_d.router.top_k == 1
    assert model_d.router.broadcast_mode is False


def test_qmix_monotonicity_and_step():
    num_agents = 3
    state_dim = 12
    embed_dim = 16
    batch_size = 4

    mixer = QMixer(num_agents=num_agents, state_dim=state_dim, embed_dim=embed_dim)

    states = torch.randn(batch_size, state_dim)
    agent_qs = torch.randn(batch_size, num_agents, requires_grad=True)

    q_tot = mixer(agent_qs, states)
    assert q_tot.shape == (batch_size, 1)

    # Monotonicity test: ∂Q_tot / ∂Q_i must be non-negative
    q_tot.sum().backward()
    assert agent_qs.grad is not None
    assert torch.all(agent_qs.grad >= -1e-6), "Monotonicity violated in QMixer"


def test_qmix_training_step():
    num_agents = 2
    obs_dim = 8
    state_dim = 16
    action_dim = 4
    batch_size = 6

    qmix = QMIX(num_agents, obs_dim, state_dim, action_dim)

    # Action selection test
    obs = {f"agent_{i}": np.random.randn(obs_dim).astype(np.float32) for i in range(num_agents)}
    action_out = qmix.select_actions(obs, deterministic=True)
    assert len(action_out["actions"]) == num_agents

    # Training step test
    batch = {
        "obs": torch.randn(batch_size, num_agents, obs_dim),
        "next_obs": torch.randn(batch_size, num_agents, obs_dim),
        "states": torch.randn(batch_size, state_dim),
        "next_states": torch.randn(batch_size, state_dim),
        "actions": torch.randint(0, action_dim, (batch_size, num_agents)),
        "rewards": torch.randn(batch_size, num_agents),
        "dones": torch.zeros(batch_size, 1),
    }

    metrics = qmix.train_step(batch)
    assert "qmix_loss" in metrics
    assert np.isfinite(metrics["qmix_loss"])


def test_comm_mappo_and_qmix_checkpointing(tmp_path):
    num_agents = 2
    obs_dim = 8
    state_dim = 16
    action_dim = 4

    # Comm-MAPPO checkpoint test
    comm_mappo = CommunicationAwareMAPPO(num_agents, obs_dim, state_dim, action_dim)
    comm_mappo.total_steps = 2500
    file_mappo = tmp_path / "comm_mappo.pt"
    comm_mappo.save_checkpoint(file_mappo)
    assert file_mappo.exists()

    comm_mappo_loaded = CommunicationAwareMAPPO(num_agents, obs_dim, state_dim, action_dim)
    comm_mappo_loaded.load_checkpoint(file_mappo)
    assert comm_mappo_loaded.total_steps == 2500

    # QMIX checkpoint test
    qmix = QMIX(num_agents, obs_dim, state_dim, action_dim)
    qmix.total_steps = 1800
    file_qmix = tmp_path / "qmix.pt"
    qmix.save_checkpoint(file_qmix)
    assert file_qmix.exists()

    qmix_loaded = QMIX(num_agents, obs_dim, state_dim, action_dim)
    qmix_loaded.load_checkpoint(file_qmix)
    assert qmix_loaded.total_steps == 1800


def test_comm_mappo_training_loop_on_env():
    """End-to-end multi-step training loop of Communication-Aware MAPPO on CooperativeWorldParallelEnv."""
    config = WorldConfig(num_agents=2, num_targets=2, num_obstacles=1, num_dynamic_obstacles=0, max_steps=15)
    env = CooperativeWorldParallelEnv(config)

    obs_dim = env.observation_space("agent_0").shape[0]
    state_dim = env.raw_world.global_state_dim
    action_dim = env.action_space("agent_0").n
    num_agents = len(env.possible_agents)
    rollout_steps = 12

    comm_mappo = CommunicationAwareMAPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        feature_dim=32,
        message_dim=4,
        ppo_epochs=2,
        batch_size=12
    )

    buffer = MultiAgentRolloutBuffer(
        buffer_size=rollout_steps,
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim
    )

    # Run 2 training iterations
    for iteration in range(2):
        buffer.reset()
        obs, infos = env.reset(seed=iteration)

        for step in range(rollout_steps):
            global_state = env.state()
            delta_obs = {a: infos[a]["delta_obs"] for a in env.possible_agents}

            action_info = comm_mappo.select_actions(
                observations=obs,
                delta_obs=delta_obs,
                state=global_state,
                deterministic=False
            )

            actions = action_info["actions"]
            comm_decisions = action_info["comm_decisions"]

            next_obs, rewards, terms, truncs, next_infos = env.step(actions, comm_decisions)

            obs_array = np.array([obs[a] for a in env.possible_agents])
            act_array = np.array([actions[a] for a in env.possible_agents])
            log_prob_array = np.array([action_info["log_probs"][a] for a in env.possible_agents])
            reward_array = np.array([rewards[a] for a in env.possible_agents])
            done_array = np.array([float(terms[a] or truncs[a]) for a in env.possible_agents])
            val_array = np.array([action_info["values"][a] for a in env.possible_agents])

            buffer.insert(obs_array, global_state, act_array, log_prob_array, reward_array, done_array, val_array)
            obs = next_obs
            infos = next_infos

            if any(terms.values()) or any(truncs.values()):
                obs, infos = env.reset(seed=iteration * 10 + step)

        final_state = env.state()
        final_info = comm_mappo.select_actions(obs, state=final_state)
        next_values = np.array([final_info["values"][a] for a in env.possible_agents])
        next_done = np.zeros(num_agents, dtype=np.float32)

        buffer.compute_gae(next_values, next_done)
        losses = comm_mappo.train_step(buffer)

        assert "actor_loss" in losses
        assert "critic_loss" in losses
        assert "gate_loss" in losses
        assert np.isfinite(losses["actor_loss"])
        assert np.isfinite(losses["critic_loss"])
        assert np.isfinite(losses["gate_loss"])
