"""
Unit and integration tests for MARL Baseline Algorithms:
Actor/Critic networks, MultiAgentRolloutBuffer, IPPO, and MAPPO CTDE pipeline.
"""

from pathlib import Path
import numpy as np
import torch
import pytest

from backend.app.rl.common.networks import ActorNetwork, CriticNetwork
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer
from backend.app.rl.algorithms.ippo import IPPO
from backend.app.rl.algorithms.mappo import MAPPO
from backend.app.envs.wrappers import CooperativeWorldParallelEnv
from backend.app.envs.cooperative_world import WorldConfig


def test_actor_and_critic_networks():
    obs_dim = 16
    action_dim = 5
    batch_size = 8

    actor = ActorNetwork(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=64)
    critic = CriticNetwork(state_dim=obs_dim, hidden_dim=64)

    obs = torch.randn(batch_size, obs_dim)

    # Actor test
    dist = actor(obs)
    actions = dist.sample()
    assert actions.shape == (batch_size,)
    log_probs, entropy = actor.evaluate_actions(obs, actions)
    assert log_probs.shape == (batch_size,)
    assert entropy.shape == (batch_size,)
    assert torch.all(entropy > 0.0)

    # Critic test
    values = critic(obs)
    assert values.shape == (batch_size, 1)


def test_multi_agent_rollout_buffer():
    buffer_size = 10
    num_agents = 3
    obs_dim = 8
    state_dim = 16

    buffer = MultiAgentRolloutBuffer(
        buffer_size=buffer_size,
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim
    )

    # Insert sample transitions
    for _ in range(buffer_size):
        obs = np.random.randn(num_agents, obs_dim).astype(np.float32)
        state = np.random.randn(state_dim).astype(np.float32)
        actions = np.random.randint(0, 5, size=num_agents)
        action_log_probs = np.random.randn(num_agents).astype(np.float32)
        rewards = np.random.randn(num_agents).astype(np.float32)
        dones = np.zeros(num_agents, dtype=np.float32)
        values = np.random.randn(num_agents).astype(np.float32)

        buffer.insert(obs, state, actions, action_log_probs, rewards, dones, values)

    assert buffer.step == buffer_size

    # Test GAE computation
    next_values = np.zeros(num_agents, dtype=np.float32)
    next_done = np.zeros(num_agents, dtype=np.float32)
    buffer.compute_gae(next_values, next_done)

    assert not np.isnan(buffer.advantages).any()
    assert not np.isnan(buffer.returns).any()

    # Test batch generator
    batch_count = 0
    total_samples = 0
    for batch in buffer.get_generator(batch_size=6):
        batch_count += 1
        total_samples += len(batch["actions"])
        assert "obs" in batch
        assert "states" in batch
        assert "advantages" in batch
        assert "returns" in batch
        assert not torch.isnan(batch["advantages"]).any()

    assert total_samples == buffer_size * num_agents


def test_ippo_step_and_training():
    num_agents = 2
    obs_dim = 12
    action_dim = 5
    buffer_size = 8

    ippo = IPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        action_dim=action_dim,
        ppo_epochs=2,
        batch_size=8
    )

    # 1. Action selection
    obs_dict = {
        "agent_0": np.random.randn(obs_dim).astype(np.float32),
        "agent_1": np.random.randn(obs_dim).astype(np.float32),
    }
    action_info = ippo.select_actions(obs_dict)
    assert len(action_info["actions"]) == 2
    assert len(action_info["log_probs"]) == 2
    assert len(action_info["values"]) == 2

    # 2. Buffer fill
    buffer = MultiAgentRolloutBuffer(buffer_size, num_agents, obs_dim, obs_dim)
    for _ in range(buffer_size):
        obs = np.random.randn(num_agents, obs_dim).astype(np.float32)
        state = np.random.randn(obs_dim).astype(np.float32)
        actions = np.array([0, 1], dtype=np.int64)
        log_probs = np.array([-0.5, -0.6], dtype=np.float32)
        rewards = np.array([1.0, 1.0], dtype=np.float32)
        dones = np.zeros(num_agents, dtype=np.float32)
        values = np.array([0.5, 0.5], dtype=np.float32)
        buffer.insert(obs, state, actions, log_probs, rewards, dones, values)

    buffer.compute_gae(np.zeros(num_agents), np.zeros(num_agents))

    # 3. Training step
    losses = ippo.train_step(buffer)
    assert "actor_loss" in losses
    assert "critic_loss" in losses
    assert "entropy" in losses
    assert np.isfinite(losses["actor_loss"])
    assert np.isfinite(losses["critic_loss"])


def test_mappo_step_and_ctde_training():
    num_agents = 3
    obs_dim = 10
    state_dim = 25
    action_dim = 5
    buffer_size = 12

    mappo = MAPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        ppo_epochs=2,
        batch_size=12
    )

    # 1. CTDE Action selection with global state
    obs_dict = {f"agent_{i}": np.random.randn(obs_dim).astype(np.float32) for i in range(num_agents)}
    global_state = np.random.randn(state_dim).astype(np.float32)

    action_info = mappo.select_actions(obs_dict, state=global_state)
    assert len(action_info["actions"]) == num_agents
    assert len(action_info["values"]) == num_agents

    # All agents share the centralized value estimate
    val_values = list(action_info["values"].values())
    assert val_values[0] == pytest.approx(val_values[1], 1e-4)

    # 2. Buffer fill
    buffer = MultiAgentRolloutBuffer(buffer_size, num_agents, obs_dim, state_dim)
    for _ in range(buffer_size):
        obs = np.random.randn(num_agents, obs_dim).astype(np.float32)
        state = np.random.randn(state_dim).astype(np.float32)
        actions = np.random.randint(0, 5, size=num_agents)
        log_probs = np.random.randn(num_agents).astype(np.float32)
        rewards = np.ones(num_agents, dtype=np.float32)
        dones = np.zeros(num_agents, dtype=np.float32)
        values = np.ones(num_agents, dtype=np.float32) * 0.5
        buffer.insert(obs, state, actions, log_probs, rewards, dones, values)

    buffer.compute_gae(np.zeros(num_agents), np.zeros(num_agents))

    # 3. Training step
    losses = mappo.train_step(buffer)
    assert "actor_loss" in losses
    assert "critic_loss" in losses
    assert "entropy" in losses
    assert np.isfinite(losses["actor_loss"])
    assert np.isfinite(losses["critic_loss"])


def test_checkpoint_save_and_load(tmp_path):
    num_agents = 2
    obs_dim = 8
    state_dim = 16
    action_dim = 4

    mappo = MAPPO(num_agents, obs_dim, state_dim, action_dim)
    mappo.total_steps = 1500
    mappo.total_episodes = 25

    checkpoint_file = tmp_path / "mappo_model.pt"
    mappo.save_checkpoint(checkpoint_file)
    assert checkpoint_file.exists()

    # Create new model instance and load
    mappo_loaded = MAPPO(num_agents, obs_dim, state_dim, action_dim)
    mappo_loaded.load_checkpoint(checkpoint_file)
    assert mappo_loaded.total_steps == 1500
    assert mappo_loaded.total_episodes == 25


def test_mappo_training_loop_convergence():
    """End-to-end multi-step training loop on CooperativeWorldParallelEnv."""
    config = WorldConfig(num_agents=2, num_targets=2, num_obstacles=1, num_dynamic_obstacles=0, max_steps=20)
    env = CooperativeWorldParallelEnv(config)

    obs_dim = env.observation_space("agent_0").shape[0]
    state_dim = env.raw_world.global_state_dim
    action_dim = env.action_space("agent_0").n
    num_agents = len(env.possible_agents)
    rollout_steps = 15

    mappo = MAPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        lr_actor=1e-3,
        lr_critic=2e-3,
        ppo_epochs=3,
        batch_size=15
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
        obs, _ = env.reset(seed=iteration)

        for step in range(rollout_steps):
            global_state = env.state()
            action_info = mappo.select_actions(obs, state=global_state)

            actions = action_info["actions"]
            next_obs, rewards, terms, truncs, _ = env.step(actions)

            obs_array = np.array([obs[a] for a in env.possible_agents])
            act_array = np.array([actions[a] for a in env.possible_agents])
            log_prob_array = np.array([action_info["log_probs"][a] for a in env.possible_agents])
            reward_array = np.array([rewards[a] for a in env.possible_agents])
            done_array = np.array([float(terms[a] or truncs[a]) for a in env.possible_agents])
            val_array = np.array([action_info["values"][a] for a in env.possible_agents])

            buffer.insert(obs_array, global_state, act_array, log_prob_array, reward_array, done_array, val_array)
            obs = next_obs
            if any(terms.values()) or any(truncs.values()):
                obs, _ = env.reset(seed=iteration * 10 + step)

        final_state = env.state()
        final_info = mappo.select_actions(obs, state=final_state)
        next_values = np.array([final_info["values"][a] for a in env.possible_agents])
        next_done = np.zeros(num_agents, dtype=np.float32)

        buffer.compute_gae(next_values, next_done)
        losses = mappo.train_step(buffer)

        assert "actor_loss" in losses
        assert "critic_loss" in losses
        assert np.isfinite(losses["actor_loss"])
        assert np.isfinite(losses["critic_loss"])
