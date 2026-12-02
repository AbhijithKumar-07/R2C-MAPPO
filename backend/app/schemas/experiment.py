"""
Pydantic Schemas for Experiment Management and Comparisons.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


class ExperimentCreate(BaseModel):
    """Payload to record a new experiment record."""
    name: str = Field(..., max_length=128)
    description: Optional[str] = None
    algorithm_name: str
    environment_name: str = "cooperative_world_2d"
    num_agents: int = 3
    random_seed: int = 42
    max_episodes: int = 100
    config_json: Optional[str] = None


class ExperimentResponse(BaseModel):
    """Experiment summary representation."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: Optional[str] = None
    algorithm_name: str
    environment_name: str
    status: str
    num_agents: int
    random_seed: int
    max_episodes: int
    created_at: datetime
    finished_at: Optional[datetime] = None
    duration_seconds: float = 0.0


class ExperimentDetailResponse(ExperimentResponse):
    """Full experiment details with associated evaluation results and checkpoints."""
    metrics_count: int = 0
    evaluation_summary: Optional[Dict[str, Any]] = None
    checkpoints_count: int = 0


class ExperimentCompareRequest(BaseModel):
    """Request payload to compare multiple experiment runs."""
    experiment_ids: List[int] = Field(..., min_length=2, max_length=10)


class ExperimentCompareItem(BaseModel):
    """Comparative summary record for one experiment in the comparison table."""
    experiment_id: int
    name: str
    algorithm: str
    status: str
    success_rate: float
    mean_return: float
    total_messages: int
    total_bytes: int
    collision_rate: float
    completion_time: float
    comm_reduction_pct: float


class ExperimentCompareResponse(BaseModel):
    """Comparison response matching ML Experiment Tracker / TrainDash layout."""
    experiments: List[ExperimentCompareItem]
    metric_curves: Dict[str, List[Dict[str, Any]]]
