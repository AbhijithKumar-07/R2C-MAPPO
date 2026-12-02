"""
Pydantic Schemas for Training Configuration, Status, and Telemetry.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class TrainingStartRequest(BaseModel):
    """Payload to launch a background training run."""
    experiment_name: str = Field(..., description="Human-readable title for the run")
    algorithm: str = Field("comm_mappo", description="Algorithm: random, ippo, mappo, comm_mappo, qmix")
    environment: str = Field("cooperative_world_2d", description="Environment identifier")
    num_agents: int = Field(3, ge=1, le=10, description="Number of agents")
    num_targets: int = Field(3, ge=1, le=10, description="Number of cooperative targets")
    max_episodes: int = Field(100, ge=1, le=10000, description="Total training episodes")
    rollout_steps: int = Field(50, ge=10, le=500, description="Steps per rollout horizon")
    learning_rate: float = Field(3e-4, ge=1e-6, le=1e-1, description="Learning rate")
    comm_cost_msg: float = Field(0.01, ge=0.0, le=1.0, description="Communication message penalty λ_msg")
    comm_cost_byte: float = Field(0.0005, ge=0.0, le=0.1, description="Communication byte penalty λ_byte")
    top_k: int = Field(1, ge=1, le=5, description="Selective delivery Top-k recipient limit")
    random_seed: int = Field(42, description="Random seed for reproducibility")
    broadcast_mode: bool = Field(False, description="Whether to broadcast to all teammates")
    enable_gate: bool = Field(True, description="Enable learnable communication gate")


class MetricPoint(BaseModel):
    """Real-time metric telemetry data point."""
    step: int
    episode: int
    actor_loss: float
    critic_loss: float
    gate_loss: float
    entropy: float
    mean_reward: float
    comm_frequency: float
    comm_reduction_pct: float


class TrainingStatusResponse(BaseModel):
    """Status summary of active or most recent training run."""
    is_training: bool
    current_experiment_id: Optional[int] = None
    experiment_name: Optional[str] = None
    algorithm: Optional[str] = None
    current_episode: int = 0
    max_episodes: int = 0
    current_step: int = 0
    mean_reward: float = 0.0
    latest_metrics: Optional[MetricPoint] = None
