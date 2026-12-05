"""
Integration and End-to-End API Tests for FastAPI Backend.
Verifies REST endpoints, simulation controls, training worker dispatch,
experiment queries, comparisons, and WebSocket connections.
"""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db.database import init_db, SessionLocal
from backend.app.db.models import Experiment, EvaluationResult, TrainingMetric


@pytest.fixture(scope="module", autouse=True)
def setup_database():
    """Initializes tables before running API tests."""
    init_db()


@pytest.fixture
def client():
    """Provides FastAPI test client."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_list_algorithms(client):
    response = client.get("/api/algorithms")
    assert response.status_code == 200
    algos = response.json()
    assert len(algos) >= 5
    ids = [a["id"] for a in algos]
    assert "r2c_mappo" in ids
    assert "comm_mappo" in ids
    assert "mappo" in ids
    assert "ippo" in ids
    assert "qmix" in ids
    assert "random" in ids


def test_simulation_lifecycle(client):
    # 1. Start simulation
    start_payload = {
        "algorithm": "comm_mappo",
        "num_agents": 3,
        "num_targets": 3,
        "num_obstacles": 1,
        "num_dynamic_obstacles": 1,
        "fps": 20,
        "random_seed": 42
    }
    res_start = client.post("/api/simulation/start", json=start_payload)
    assert res_start.status_code == 200
    state = res_start.json()
    assert state["is_running"] is True
    assert state["num_agents"] == 3

    # 2. Control step
    res_step = client.post("/api/simulation/control", json={"command": "step"})
    assert res_step.status_code == 200
    assert "frame" in res_step.json()

    # 3. Check state
    res_state = client.get("/api/simulation/state")
    assert res_state.status_code == 200
    assert res_state.json()["current_step"] >= 1

    # 4. Stop simulation
    res_stop = client.post("/api/simulation/stop")
    assert res_stop.status_code == 200


def test_training_lifecycle(client):
    # 1. Start training
    train_payload = {
        "experiment_name": "Test Quick Run",
        "algorithm": "random",
        "environment": "cooperative_world_2d",
        "num_agents": 2,
        "num_targets": 2,
        "max_episodes": 2,
        "rollout_steps": 10,
        "learning_rate": 0.001,
        "comm_cost_msg": 0.01,
        "comm_cost_byte": 0.0005,
        "top_k": 1,
        "random_seed": 42
    }
    res_start = client.post("/api/training/start", json=train_payload)
    assert res_start.status_code == 200
    assert "experiment_id" in res_start.json()

    # 2. Status
    res_status = client.get("/api/training/status")
    assert res_status.status_code == 200

    # 3. Stop training
    res_stop = client.post("/api/training/stop")
    assert res_stop.status_code == 200


def test_experiments_and_comparisons(client):
    # Pre-populate an experiment to ensure deterministic standalone execution
    db = SessionLocal()
    try:
        exp = Experiment(
            name="Benchmarking Seed 42",
            algorithm_name="comm_mappo",
            environment_name="cooperative_world_2d",
            status="completed",
            num_agents=3,
            random_seed=42,
            max_episodes=50
        )
        db.add(exp)
        db.commit()
        db.refresh(exp)

        metric = TrainingMetric(
            experiment_id=exp.id,
            step=10,
            episode=1,
            mean_reward=15.5,
            comm_reduction_pct=65.2
        )
        db.add(metric)
        db.commit()
        target_id = exp.id
    finally:
        db.close()

    # List experiments
    res_list = client.get("/api/experiments")
    assert res_list.status_code == 200
    experiments = res_list.json()
    assert len(experiments) >= 1

    # Details
    res_detail = client.get(f"/api/experiments/{target_id}")
    assert res_detail.status_code == 200
    assert res_detail.json()["id"] == target_id

    # Comparison
    res_compare = client.post("/api/experiments/compare", json={"experiment_ids": [target_id, target_id]})
    assert res_compare.status_code == 200
    compare_data = res_compare.json()
    assert "experiments" in compare_data
    assert "metric_curves" in compare_data


def test_interactive_demo_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Communication-Efficient MARL Simulator" in response.text


def test_websocket_simulation_connection(client):
    with client.websocket_connect("/ws/simulation") as websocket:
        websocket.send_text("ping")


def test_r2c_checkpoint_loading_and_research_results_api(client, tmp_path):
    from backend.app.rl.r2c.r2c_mappo import R2CConfig, R2CMAPPOPolicy
    from backend.app.envs.warehouse_env import WarehouseEnv

    env = WarehouseEnv()
    cfg = R2CConfig.preset("r2c_mappo", env.observation_dim, env.state_dim, env.max_agents)
    pol = R2CMAPPOPolicy(cfg)
    ckpt_file = tmp_path / "test_r2c.pt"
    pol.save_checkpoint(ckpt_file)

    res_list = client.get("/api/simulation/checkpoints")
    assert res_list.status_code == 200
    assert isinstance(res_list.json(), list)

    res_start = client.post(
        "/api/simulation/start",
        json={
            "algorithm": "r2c_mappo",
            "policy_mode": "trained",
            "checkpoint_path": str(ckpt_file),
            "layout_preset": "small",
            "num_agents": 4,
            "random_seed": 1001,
        },
    )
    assert res_start.status_code == 200
    st = res_start.json()
    assert st["policy_mode"] == "trained"
    assert st["checkpoint_status"] == "loaded"
    assert st["action_source"] == "neural_actor"
    assert st["fallback_active"] is False
    assert st["inference_error"] is None
    assert st["layout_preset"] == "small"

    res_step = client.post("/api/simulation/control", json={"command": "step"})
    assert res_step.status_code == 200
    frame = res_step.json()["frame"]
    assert frame["policy_mode"] == "trained"
    assert frame["action_source"] == "neural_actor"
    assert frame["fallback_active"] is False
    assert "racks" in frame and len(frame["racks"]) >= 1
    assert "channel_stats" in frame
    client.post("/api/simulation/stop")

    # Verify missing checkpoint does NOT silently claim trained mode
    res_missing = client.post(
        "/api/simulation/start",
        json={
            "algorithm": "r2c_mappo",
            "policy_mode": "trained",
            "checkpoint_path": str(tmp_path / "does_not_exist.pt"),
            "layout_preset": "small",
            "num_agents": 4,
            "random_seed": 1001,
        },
    )
    assert res_missing.status_code == 200
    st_miss = res_missing.json()
    assert st_miss["policy_mode"] == "heuristic"
    assert st_miss["checkpoint_status"] == "not_found"
    assert st_miss["action_source"] == "heuristic_fallback"
    assert st_miss["fallback_active"] is True
    assert st_miss["inference_error"] is not None
    client.post("/api/simulation/stop")

    res_research = client.get("/api/experiments/research-results")
    assert res_research.status_code == 200
    payload = res_research.json()
    assert "has_research_results" in payload
    assert payload["has_500k_results"] is True
    assert payload["has_bottleneck_results"] is True
    assert len(payload["suite_500k"]["summary_12sc"]) >= 9
    assert payload["suite_500k"]["summary_12sc"][0]["algorithm"] == "r2c_mappo"
    assert len(payload["bottleneck_n6"]["rows"]) >= 70
    assert len(payload["progression"]["learning_curves"]) >= 5
    assert len(payload["progression"]["ablations_and_budgets"]) >= 20

    res_algs = client.get("/api/algorithms")
    assert res_algs.status_code == 200
    v31 = [a for a in res_algs.json() if a["id"] == "r2c_mappo_v3_1"]
    assert len(v31) == 1 and v31[0]["benchmark_500k"]["mean_return_12sc"] == 53.51

    res_fig = client.get("/api/experiments/figures/fig1_pareto_return_vs_messages.png")
    assert res_fig.status_code == 200
    assert "image/png" in res_fig.headers.get("content-type", "")

