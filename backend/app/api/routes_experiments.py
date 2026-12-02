"""
FastAPI Routes for Experiment History, Details, and Multi-Run Comparisons.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.schemas.experiment import (
    ExperimentResponse,
    ExperimentDetailResponse,
    ExperimentCompareRequest,
    ExperimentCompareResponse
)
from backend.app.core.experiment_manager import ExperimentManager

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.get("", response_model=List[ExperimentResponse])
def list_experiments(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    status: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Returns paginated list of MARL experiments."""
    return ExperimentManager.list_experiments(db=db, skip=skip, limit=limit, status=status)


@router.get("/{experiment_id}", response_model=ExperimentDetailResponse)
def get_experiment_details(experiment_id: int, db: Session = Depends(get_db)):
    """Returns detailed metrics and evaluation stats for an experiment."""
    details = ExperimentManager.get_experiment_details(db, experiment_id)
    if not details:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return details


@router.post("/compare", response_model=ExperimentCompareResponse)
def compare_experiments(request: ExperimentCompareRequest, db: Session = Depends(get_db)):
    """Generates comparative analytics and multi-run metric curves."""
    return ExperimentManager.compare_experiments(db, request.experiment_ids)
