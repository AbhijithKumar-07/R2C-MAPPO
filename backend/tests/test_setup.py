"""
Phase 1 Setup & Environment Unit Tests.
Verifies project directories, imports, and dataset preprocessing pipelines.
"""

from pathlib import Path
import json
import pytest


def test_directory_structure():
    base_dir = Path(__file__).resolve().parent.parent.parent
    assert (base_dir / "backend").is_dir(), "backend dir missing"
    assert (base_dir / "frontend").is_dir(), "frontend dir missing"
    assert (base_dir / "docs").is_dir(), "docs dir missing"
    assert (base_dir / "datasets").is_dir(), "datasets dir missing"
    assert (base_dir / "scripts").is_dir(), "scripts dir missing"
    assert (base_dir / "PROJECT_PROGRESS.md").is_file(), "PROJECT_PROGRESS.md missing"
    assert (base_dir / "docs" / "REPOSITORY_EVALUATION.md").is_file(), "REPOSITORY_EVALUATION.md missing"
    assert (base_dir / "docs" / "ARCHITECTURE.md").is_file(), "ARCHITECTURE.md missing"


def test_dataset_preprocess_starcraft(tmp_path):
    from datasets.starcraft2.preprocess import preprocess_starcraft2_actions
    out_file = tmp_path / "starcraft_out.json"
    data = preprocess_starcraft2_actions(Path("non_existent.csv"), out_file)
    assert out_file.exists()
    assert "mean_apm" in data
    assert "action_distribution" in data
    assert sum(data["action_distribution"].values()) == pytest.approx(1.0, 0.01)


def test_dataset_preprocess_traffic(tmp_path):
    from datasets.traffic.preprocess import generate_traffic_density_profile
    out_file = tmp_path / "traffic_out.json"
    data = generate_traffic_density_profile(out_file)
    assert out_file.exists()
    assert len(data["normalized_density"]) == 24
    assert max(data["normalized_density"]) <= 1.0
    assert min(data["normalized_density"]) >= 0.0


def test_dataset_preprocess_vanet(tmp_path):
    from datasets.vanet.preprocess import generate_vanet_channel_parameters
    out_file = tmp_path / "vanet_out.json"
    data = generate_vanet_channel_parameters(out_file)
    assert out_file.exists()
    assert "nominal_channel" in data
    assert "constrained_channel" in data
    assert data["nominal_channel"]["packet_drop_rate"] < data["constrained_channel"]["packet_drop_rate"]

