"""
Pydantic Schemas for Interactive 2D Simulation and Canvas Streaming.
"""

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field


class SimulationStartRequest(BaseModel):
    """Configuration to spin up an interactive simulation session."""
    algorithm: str = Field("comm_mappo", description="Algorithm controlling the agents")
    checkpoint_id: Optional[int] = Field(None, description="Optional saved model checkpoint ID to load")
    num_agents: int = Field(3, ge=1, le=10)
    num_targets: int = Field(3, ge=1, le=10)
    num_obstacles: int = Field(2, ge=0, le=10)
    num_dynamic_obstacles: int = Field(2, ge=0, le=10)
    fps: int = Field(20, ge=5, le=60, description="WebSocket streaming frame rate")
    random_seed: int = Field(42)


class SimulationControlRequest(BaseModel):
    """Controls simulation execution state."""
    command: str = Field(..., description="start, pause, resume, reset, step")
    speed_multiplier: Optional[float] = Field(1.0, ge=0.25, le=4.0)


class SimulationStateResponse(BaseModel):
    """High-level simulation status."""
    is_running: bool
    is_paused: bool
    current_step: int
    max_steps: int
    algorithm: str
    num_agents: int
    total_collisions: int
    total_messages: int
    total_bytes: int
    all_targets_covered: bool
