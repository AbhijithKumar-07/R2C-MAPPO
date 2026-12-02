"""
FastAPI Routes for MARL Training Management.
"""

from fastapi import APIRouter, HTTPException
from backend.app.schemas.training import TrainingStartRequest, TrainingStatusResponse
from backend.app.core.training_manager import training_manager

router = APIRouter(prefix="/training", tags=["Training"])


@router.post("/start")
async def start_training_job(request: TrainingStartRequest):
    """Launches a new asynchronous background training job."""
    result = training_manager.start_training(request)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@router.post("/stop")
async def stop_training_job():
    """Stops the active background training job."""
    return training_manager.stop_training()


@router.get("/status", response_model=TrainingStatusResponse)
async def get_training_status():
    """Returns real-time status of training workers."""
    return training_manager.get_status()
