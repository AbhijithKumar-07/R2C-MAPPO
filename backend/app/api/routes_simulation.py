"""
FastAPI Routes for 2D Interactive Simulation Controls.
"""

from fastapi import APIRouter, HTTPException
from backend.app.schemas.simulation import (
    SimulationStartRequest,
    SimulationControlRequest,
    SimulationStateResponse
)
from backend.app.core.simulation_manager import sim_manager

router = APIRouter(prefix="/simulation", tags=["Simulation"])


@router.post("/start")
async def start_simulation(request: SimulationStartRequest):
    """Initializes and runs interactive simulation world."""
    state = sim_manager.start_session(
        algorithm=request.algorithm,
        num_agents=request.num_agents,
        num_targets=request.num_targets,
        num_obstacles=request.num_obstacles,
        num_dynamic_obstacles=request.num_dynamic_obstacles,
        fps=request.fps,
        random_seed=request.random_seed
    )
    return state


@router.post("/control")
async def control_simulation(request: SimulationControlRequest):
    """Controls simulation execution: pause, resume, reset, speed."""
    cmd = request.command.lower()
    if cmd == "pause":
        sim_manager.pause_session()
    elif cmd == "resume":
        sim_manager.resume_session()
    elif cmd == "stop":
        sim_manager.stop_session()
    elif cmd == "step":
        frame = sim_manager.step_once()
        return {"message": "Stepped 1 frame", "frame": frame}
    else:
        raise HTTPException(status_code=400, detail=f"Unknown command: {cmd}")

    if request.speed_multiplier:
        sim_manager.speed_multiplier = request.speed_multiplier

    return sim_manager.get_state()


@router.post("/stop")
async def stop_simulation():
    """Stops the active simulation loop."""
    sim_manager.stop_session()
    return {"message": "Simulation stopped successfully"}


@router.get("/state", response_model=SimulationStateResponse)
async def get_simulation_state():
    """Returns status of interactive simulation."""
    return sim_manager.get_state()
