"""
Pydantic Schemas for Interactive 2D Simulation and Canvas Streaming.
"""

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field


class SimulationStartRequest(BaseModel):
    """Configuration to spin up an interactive simulation session."""
    algorithm: str = Field("r2c_mappo", description="Algorithm: r2c_mappo, mappo, ippo, dense_mappo, heuristic_astar, etc.")
    policy_mode: str = Field("heuristic", description="Policy execution mode: 'heuristic' or 'trained'")
    checkpoint_id: Optional[int] = Field(None, description="Optional saved DB model checkpoint ID to load")
    checkpoint_path: Optional[str] = Field(None, description="Optional filesystem path to .pt checkpoint")
    layout_preset: str = Field("medium", description="Procedural warehouse preset: small, medium, large, bottleneck")
    channel_mode: str = Field("gilbert_elliott", description="Channel mode: ideal, bernoulli, gilbert_elliott, combined")
    packet_drop_prob: float = Field(0.05, ge=0.0, le=1.0)
    delay_ms: float = Field(50.0, ge=0.0, le=500.0)
    num_agents: int = Field(4, ge=1, le=8)
    num_targets: int = Field(4, ge=1, le=10)
    num_obstacles: int = Field(2, ge=0, le=10)
    num_dynamic_obstacles: int = Field(2, ge=0, le=10)
    fps: int = Field(20, ge=5, le=60, description="WebSocket streaming frame rate")
    random_seed: int = Field(1001)


class SimulationControlRequest(BaseModel):
    """Controls simulation execution state."""
    command: str = Field(..., description="start, pause, resume, stop, reset, step")
    speed_multiplier: Optional[float] = Field(1.0, ge=0.25, le=4.0)


class LoadCheckpointRequest(BaseModel):
    """Loads a trained PyTorch checkpoint into the live simulation viewer."""
    checkpoint_id: Optional[int] = None
    checkpoint_path: Optional[str] = None
    algorithm: Optional[str] = None


class SimulationStateResponse(BaseModel):
    """High-level simulation status."""
    is_running: bool
    is_paused: bool
    current_step: int
    max_steps: int
    algorithm: str
    policy_mode: str = "heuristic"
    checkpoint_id: Optional[int] = None
    checkpoint_path: Optional[str] = None
    checkpoint_status: str = "not_requested"
    action_source: str = "heuristic_astar_planner"
    inference_error: Optional[str] = None
    fallback_active: bool = False
    loaded_model_metadata: Optional[Dict[str, Any]] = None
    layout_seed: int = 1001
    layout_preset: str = "medium"
    channel_mode: str = "gilbert_elliott"
    num_agents: int
    total_collisions: int
    total_messages: int
    total_bytes: int
    completed_orders: int = 0
    all_targets_covered: bool = False
