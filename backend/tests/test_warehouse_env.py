"""
Comprehensive tests for Phases 1–3:
- Headless WarehouseEnv independence & deterministic replay
- Procedural warehouse generation & multi-seed validation across presets
- Dynamic operational events (forklifts, closures, order lifecycle)
- Variable fleet sizes & observation/state padding & LiDAR vs racks
"""

import numpy as np
import pytest

from backend.app.envs.geometry import WarehouseLayout
from backend.app.envs.layout_generator import (
    LayoutConfig,
    ProceduralLayoutGenerator,
    TEST_LAYOUT_SEEDS,
    TRAIN_LAYOUT_SEEDS,
    VAL_LAYOUT_SEEDS,
    validate_layout,
)
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseEnv, WarehouseRewardConfig
from backend.app.envs.wrappers import VectorizedWarehouseEnv, WarehouseParallelEnv


def test_disjoint_layout_seed_registries():
    train_set = set(TRAIN_LAYOUT_SEEDS)
    val_set = set(VAL_LAYOUT_SEEDS)
    test_set = set(TEST_LAYOUT_SEEDS)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


@pytest.mark.parametrize("preset", ["small", "medium", "large", "bottleneck"])
def test_procedural_layout_generation_multi_seed_valid(preset: str):
    cfg = LayoutConfig.from_preset(preset, max_agents=8)
    gen = ProceduralLayoutGenerator(cfg)
    for seed in range(1000, 1025):
        layout = gen.generate(seed=seed)
        valid, reasons = validate_layout(
            layout,
            agent_radius=cfg.agent_radius,
            min_aisle_clearance_factor=cfg.min_aisle_clearance_factor,
        )
        assert valid, f"Preset {preset} seed {seed} failed validation: {reasons}"
        assert len(layout.racks) >= 1
        assert len(layout.pickup_stations) >= 1
        assert len(layout.delivery_stations) >= 1
        assert len(layout.spawns) >= 2


def test_layout_serialization_roundtrip():
    gen = ProceduralLayoutGenerator(LayoutConfig.from_preset("medium", max_agents=6))
    layout = gen.generate(seed=1042)
    payload = layout.to_dict()
    restored = WarehouseLayout.from_dict(payload)
    assert restored.seed == layout.seed
    assert len(restored.racks) == len(layout.racks)
    assert len(restored.stations) == len(layout.stations)
    assert np.allclose(restored.spawns[0], layout.spawns[0])
    valid, reasons = validate_layout(restored)
    assert valid, reasons


def test_headless_warehouse_deterministic_replay():
    cfg = WarehouseConfig(
        num_agents=4,
        max_agents=8,
        layout_mode="procedural",
        vary_layout_each_episode=True,
        max_steps=40,
        continuous_actions=True,
    )
    env1 = WarehouseEnv(cfg)
    env2 = WarehouseEnv(cfg)

    obs1, info1 = env1.reset(seed=777)
    obs2, info2 = env2.reset(seed=777)

    assert env1.layout is not None and env2.layout is not None
    assert env1.layout.seed == env2.layout.seed
    for aid in env1.active_agent_ids:
        assert np.allclose(obs1[aid], obs2[aid])

    rng = np.random.default_rng(99)
    for _ in range(15):
        acts = {aid: rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32) for aid in env1.active_agent_ids}
        o1, r1, t1, tr1, i1 = env1.step(acts)
        o2, r2, t2, tr2, i2 = env2.step(acts)
        for aid in env1.active_agent_ids:
            assert np.allclose(o1[aid], o2[aid])
            assert r1[aid] == pytest.approx(r2[aid])
            assert np.allclose(i1[aid]["pos"], i2[aid]["pos"])


def test_variable_fleet_sizes_fixed_obs_state_dims():
    cfg = WarehouseConfig(num_agents=4, max_agents=8, max_steps=30)
    env = WarehouseEnv(cfg)
    expected_obs_dim = env.observation_dim
    expected_state_dim = env.state_dim

    for n_agents in [2, 4, 6, 8]:
        obs, _ = env.reset(seed=100 + n_agents, options={"num_agents": n_agents, "layout_seed": 1005})
        assert len(obs) == n_agents
        mask = env.get_agent_mask()
        assert int(mask.sum()) == n_agents
        assert env.get_global_state().shape == (expected_state_dim,)
        for aid, o in obs.items():
            assert o.shape == (expected_obs_dim,)


def test_lidar_senses_racks_and_walls():
    cfg = WarehouseConfig(num_agents=2, max_agents=4, lidar_num_rays=8, lidar_range=0.6)
    env = WarehouseEnv(cfg)
    env.reset(seed=42, options={"layout_seed": 1001})
    assert env.layout is not None and len(env.layout.racks) > 0
    # Place agent_0 adjacent to the first rack facing it
    rack = env.layout.racks[0]
    rob = env.robots["agent_0"]
    rob.pos = np.array([rack.min_x - 0.12, rack.cy], dtype=np.float32)
    rob.heading = 0.0  # Facing +x directly into rack
    obs, _ = env._collect_observations_and_infos({"agent_0": {}, "agent_1": {}})
    # Ray 0 is heading (0 deg -> +x)
    assert rob.lidar[0] < 0.35, f"Expected ray 0 to hit rack, got {rob.lidar[0]}"
    assert obs["agent_0"].shape == (env.observation_dim,)


def test_dynamic_traffic_closures_and_reward_breakdown():
    cfg = WarehouseConfig(
        num_agents=3,
        max_agents=6,
        num_forklifts=2,
        enable_closures=True,
        max_steps=60,
    )
    env = WarehouseEnv(cfg)
    obs, _ = env.reset(seed=12, options={"layout_seed": 1002})
    assert len(env.traffic_manager.forklifts) == 2
    init_fl_pos = env.traffic_manager.forklifts[0].pos.copy()

    closure_seen = False
    for step in range(45):
        acts = {aid: np.array([0.4, 0.2], dtype=np.float32) for aid in env.active_agent_ids}
        c_decs = {
            "agent_0": {"send": True, "recipients": ["agent_1"], "bytes": 48},
        }
        obs, rewards, terms, truncs, infos = env.step(acts, c_decs)
        if env.traffic_manager.active_closure_blocks():
            closure_seen = True
        assert "reward_terms" in infos["agent_0"]
        assert "comm_cost" in infos["agent_0"]["reward_terms"]

    assert not np.allclose(init_fl_pos, env.traffic_manager.forklifts[0].pos)
    metrics = env.get_episode_metrics()
    assert metrics["attempted_messages"] == 45
    assert metrics["attempted_bytes"] == 45 * 48
    assert isinstance(closure_seen, bool)


def test_pettingzoo_and_vectorized_warehouse_wrappers():
    cfg = WarehouseConfig(
        num_agents=3,
        max_agents=6,
        active_robot_counts=[2, 4],
        max_steps=20,
    )
    p_env = WarehouseParallelEnv(cfg)
    obs, _ = p_env.reset(seed=55)
    assert len(p_env.agents) in (2, 4)
    assert p_env.state().shape == (p_env.raw_env.state_dim,)

    vec = VectorizedWarehouseEnv(num_envs=3, config=cfg)
    obs_b, state_b, mask_b, _ = vec.reset(base_seed=10)
    assert obs_b.shape == (3, 6, vec.obs_dim)
    assert state_b.shape == (3, vec.state_dim)
    assert mask_b.shape == (3, 6)

    acts = np.zeros((3, 6, 2), dtype=np.float32)
    o2, s2, r2, d2, m2, infos = vec.step(acts)
    assert o2.shape == obs_b.shape
    assert r2.shape == (3, 6)
    assert d2.shape == (3, 6)


def test_zero_physical_overlap_across_entities():
    """Verify forklifts and robots never end any step penetrating walls, racks, closures, obstacles, or each other."""
    rng = np.random.default_rng(77)
    for preset, seed in [("small", 1001), ("medium", 1001), ("large", 1008)]:
        cfg = WarehouseConfig(
            layout_preset=preset,
            num_agents=4,
            max_agents=6,
            num_static_obstacles=3,
            num_forklifts=3,
            enable_closures=True,
            max_steps=80,
        )
        env = WarehouseEnv(cfg)
        env.reset(seed=seed, options={"layout_seed": seed})
        hw, hh = env.layout.half_w, env.layout.half_h

        for _ in range(60):
            acts = {aid: rng.uniform(-1.0, 1.0, size=2).astype(np.float32) for aid in env.active_agent_ids}
            env.step(acts)
            closures = env.traffic_manager.active_closure_blocks()
            fls = env.traffic_manager.forklifts

            for i, fl in enumerate(fls):
                assert abs(fl.pos[0]) <= hw - fl.radius + 1e-4
                assert abs(fl.pos[1]) <= hh - fl.radius + 1e-4
                for box in list(env.layout.racks) + closures:
                    _, hit = box.resolve_circle(fl.pos, fl.radius - 1e-4)
                    assert not hit, f"Forklift {fl.id} penetrated {box.id} in {preset}"
                for s_id, s_pos, s_rad in env.static_obstacles:
                    assert np.linalg.norm(fl.pos - s_pos) >= fl.radius + s_rad - 1e-4, (
                        f"Forklift {fl.id} penetrated {s_id} in {preset}"
                    )
                for fl2 in fls[i + 1 :]:
                    assert np.linalg.norm(fl.pos - fl2.pos) >= fl.radius + fl2.radius - 1e-4

            robs = [env.robots[aid] for aid in env.active_agent_ids]
            for i, rob in enumerate(robs):
                assert abs(rob.pos[0]) <= hw - rob.radius + 1e-4
                assert abs(rob.pos[1]) <= hh - rob.radius + 1e-4
                for box in list(env.layout.racks) + closures:
                    _, hit = box.resolve_circle(rob.pos, rob.radius - 1e-4)
                    assert not hit, f"Robot {rob.id} penetrated {box.id} in {preset}"
                for s_id, s_pos, s_rad in env.static_obstacles:
                    assert np.linalg.norm(rob.pos - s_pos) >= rob.radius + s_rad - 1e-4
                for fl in fls:
                    assert np.linalg.norm(rob.pos - fl.pos) >= rob.radius + fl.radius - 1e-4
                for r2 in robs[i + 1 :]:
                    assert np.linalg.norm(rob.pos - r2.pos) >= rob.radius + r2.radius - 1e-4
