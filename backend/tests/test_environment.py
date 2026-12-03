"""
Comprehensive test suite for CooperativeWorld2D, PettingZoo ParallelEnv wrapper,
kinematics, collisions, observations, configurable rewards, and random policy rollouts.
"""

import numpy as np
import pytest

from backend.app.envs.cooperative_world import CooperativeWorld2D, WorldConfig, RewardConfig
from backend.app.envs.wrappers import CooperativeWorldParallelEnv
from backend.app.rl.algorithms.random_policy import RandomPolicy, RandomCommPolicy


def test_world_initialization():
    config = WorldConfig(num_agents=3, num_targets=3, num_obstacles=2, num_dynamic_obstacles=2)
    world = CooperativeWorld2D(config)
    obs, infos = world.reset(seed=123)

    assert len(world.agents) == 3
    assert len(world.targets) == 3
    assert len(world.obstacles) == 4  # 2 stationary + 2 dynamic
    assert len(obs) == 3
    assert len(infos) == 3

    for agent_id, agent in world.agents.items():
        assert np.all(np.abs(agent.pos) <= config.world_bounds)
        assert agent_id in obs
        assert obs[agent_id].ndim == 1


def test_agent_movement_and_clamping():
    config = WorldConfig(num_agents=2, max_agent_speed=0.1, world_bounds=1.0)
    world = CooperativeWorld2D(config)
    world.reset(seed=42)

    initial_pos = world.agents["agent_0"].pos.copy()
    # Action 2 is Move Right (positive x)
    actions = {"agent_0": 2, "agent_1": 0}
    world.step(actions)

    new_pos = world.agents["agent_0"].pos
    assert new_pos[0] > initial_pos[0]  # Moved in positive x direction
    assert np.all(np.abs(new_pos) <= config.world_bounds)


def test_obstacle_and_agent_collision():
    config = WorldConfig(num_agents=2, num_obstacles=1, num_dynamic_obstacles=0)
    world = CooperativeWorld2D(config)
    world.reset(seed=42)

    # Manually place agent_0 and agent_1 very close to cause a collision
    world.agents["agent_0"].pos = np.array([0.0, 0.0], dtype=np.float32)
    world.agents["agent_1"].pos = np.array([0.02, 0.0], dtype=np.float32)  # within agent_radius (0.04) * 2

    # Step with no-op
    actions = {"agent_0": 0, "agent_1": 0}
    _, _, _, _, infos = world.step(actions)

    assert len(infos["agent_0"]["agent_collisions"]) > 0
    assert "agent_1" in infos["agent_0"]["agent_collisions"]
    assert world.total_collisions > 0


def test_target_coverage_and_cooperative_completion():
    config = WorldConfig(num_agents=2, num_targets=2, num_obstacles=0, num_dynamic_obstacles=0)
    world = CooperativeWorld2D(config)
    world.reset(seed=42)

    # Place agents exactly on target positions
    world.agents["agent_0"].pos = world.targets[0].pos.copy()
    world.agents["agent_1"].pos = world.targets[1].pos.copy()

    actions = {"agent_0": 0, "agent_1": 0}
    observations, rewards, terminations, truncations, infos = world.step(actions)

    assert world.targets[0].is_covered
    assert world.targets[1].is_covered
    assert all(terminations.values())  # Completed episode
    assert rewards["agent_0"] > 10.0  # Includes coverage bonus + all covered bonus


def test_dynamic_obstacle_movement():
    config = WorldConfig(num_agents=1, num_obstacles=0, num_dynamic_obstacles=2, dynamic_obstacle_speed=0.05)
    world = CooperativeWorld2D(config)
    world.reset(seed=42)

    dyn_obs = [o for o in world.obstacles if o.is_dynamic]
    assert len(dyn_obs) == 2
    initial_pos = dyn_obs[0].pos.copy()

    actions = {"agent_0": 0}
    world.step(actions)

    assert not np.allclose(dyn_obs[0].pos, initial_pos)
    assert np.all(np.abs(dyn_obs[0].pos) <= config.world_bounds)


def test_observation_dimensions_and_differential():
    config = WorldConfig(num_agents=3, num_targets=3, num_obstacles=2, num_dynamic_obstacles=1)
    world = CooperativeWorld2D(config)
    obs, _ = world.reset(seed=42)

    obs_dim = world.observation_dim
    assert obs["agent_0"].shape == (obs_dim,)
    assert not np.isnan(obs["agent_0"]).any()

    # Step with movement to create delta_obs > 0
    actions = {"agent_0": 1, "agent_1": 2, "agent_2": 3}
    new_obs, _, _, _, infos = world.step(actions)

    assert infos["agent_0"]["delta_obs"] > 0.0
    assert not np.isnan(new_obs["agent_0"]).any()


def test_reward_config_isolation():
    # Test step cost and collision penalty
    reward_cfg = RewardConfig(
        step_cost=0.1,
        collision_penalty=5.0,
        comm_msg_cost=0.5,
        comm_byte_cost=0.01,
        target_coverage_reward=10.0,
        all_targets_covered_bonus=50.0,
        distance_shaping_weight=0.0
    )
    config = WorldConfig(num_agents=2, num_targets=1, num_obstacles=0, num_dynamic_obstacles=0)
    world = CooperativeWorld2D(config, reward_cfg)
    world.reset(seed=42)

    # Place agents far from target and away from each other
    world.agents["agent_0"].pos = np.array([-0.5, -0.5], dtype=np.float32)
    world.agents["agent_1"].pos = np.array([0.5, 0.5], dtype=np.float32)
    world.targets[0].pos = np.array([0.0, 0.0], dtype=np.float32)

    actions = {"agent_0": 0, "agent_1": 0}
    comm_decisions = {
        "agent_0": {"send": True, "recipients": ["agent_1"], "bytes": 10},
        "agent_1": {"send": False, "recipients": [], "bytes": 0}
    }

    _, rewards, _, _, _ = world.step(actions, comm_decisions)

    # agent_1 only has step_cost (-0.1)
    assert rewards["agent_1"] == pytest.approx(-0.1, 0.001)

    # agent_0 has step_cost (-0.1) + comm_msg_cost (-0.5) + comm_byte_cost (-0.01 * 10 = -0.1) = -0.7
    assert rewards["agent_0"] == pytest.approx(-0.7, 0.001)


def test_pettingzoo_parallel_env():
    env = CooperativeWorldParallelEnv()
    obs, infos = env.reset(seed=99)

    assert len(obs) == 3
    for agent in env.possible_agents:
        assert agent in env.observation_spaces
        assert agent in env.action_spaces
        act_space = env.action_space(agent)
        assert act_space.n == 5

    # Step through environment
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)

    assert len(obs) == 3
    assert len(rewards) == 3
    assert len(terms) == 3
    assert len(truncs) == 3

    # Global state for CTDE centralized critic
    global_state = env.state()
    assert isinstance(global_state, np.ndarray)
    assert global_state.ndim == 1
    assert len(global_state) == env.raw_world.global_state_dim


def test_random_policy_multi_episode_rollout():
    env = CooperativeWorldParallelEnv()
    policy = RandomCommPolicy(env.action_space("agent_0"), comm_prob=0.4, seed=42)

    num_episodes = 5
    for ep in range(num_episodes):
        obs, infos = env.reset(seed=100 + ep)
        ep_reward = {a: 0.0 for a in env.possible_agents}
        done = False
        steps = 0

        while not done and steps < 50:
            actions = policy.select_actions(obs)
            comm_decisions = policy.select_comm_decisions(obs)
            obs, rewards, terms, truncs, infos = env.step(actions, comm_decisions)

            for a, r in rewards.items():
                ep_reward[a] += r

            steps += 1
            done = any(terms.values()) or any(truncs.values())

        assert steps > 0
        assert all(np.isfinite(list(ep_reward.values())))


def test_render_frame_structure():
    env = CooperativeWorldParallelEnv()
    env.reset(seed=1)
    frame = env.get_render_frame()

    assert "step" in frame
    assert "agents" in frame
    assert "targets" in frame
    assert "obstacles" in frame
    assert "comm_links" in frame
    assert "stats" in frame

    # Check normalized canvas coordinates [0, 1]
    for agent in frame["agents"]:
        assert 0.0 <= agent["position"]["x"] <= 1.0
        assert 0.0 <= agent["position"]["y"] <= 1.0
        assert "speed" in agent
        assert "reward" in agent

    for target in frame["targets"]:
        assert 0.0 <= target["position"]["x"] <= 1.0
        assert 0.0 <= target["position"]["y"] <= 1.0
        assert "is_covered" in target


def test_lidar_wall_detection():
    config = WorldConfig(num_agents=1, num_obstacles=0, num_dynamic_obstacles=0, lidar_num_rays=8, lidar_range=0.4)
    world = CooperativeWorld2D(config)
    world.reset(seed=42)

    agent = world.agents["agent_0"]
    agent.pos = np.array([0.85, 0.0], dtype=np.float32)
    agent.heading = 0.0

    lidar = world.compute_lidar(agent)
    assert lidar.shape == (8,)
    assert lidar[0] == pytest.approx(0.15 / 0.4, abs=1e-4)
    assert lidar[4] == pytest.approx(1.0, abs=1e-4)  # Opposite direction (-x) is clear


def test_lidar_obstacle_and_agent_detection():
    config = WorldConfig(
        num_agents=2, num_obstacles=1, num_dynamic_obstacles=0,
        obstacle_radius=0.05, agent_radius=0.04, lidar_num_rays=8, lidar_range=0.4
    )
    world = CooperativeWorld2D(config)
    world.reset(seed=42)

    a0 = world.agents["agent_0"]
    a1 = world.agents["agent_1"]
    a0.pos = np.array([0.0, 0.0], dtype=np.float32)
    a0.heading = 0.0
    a1.pos = np.array([0.0, 0.24], dtype=np.float32)
    world.obstacles[0].pos = np.array([0.20, 0.0], dtype=np.float32)

    lidar = world.compute_lidar(a0)
    assert lidar[0] == pytest.approx((0.20 - 0.05) / 0.4, abs=1e-4)  # Ray 0 (+x) hits obstacle
    assert lidar[2] == pytest.approx((0.24 - 0.04) / 0.4, abs=1e-4)  # Ray 2 (+y) hits agent_1
    assert lidar[4] == pytest.approx(1.0, abs=1e-4)                  # Ray 4 (-x) is clear

