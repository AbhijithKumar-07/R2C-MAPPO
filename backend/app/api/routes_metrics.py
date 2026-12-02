"""
FastAPI Routes for Metrics Telemetry and CSV Export.
"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.db.models import TrainingMetric
from backend.app.schemas.training import MetricPoint
from backend.app.core.experiment_manager import ExperimentManager

router = APIRouter(prefix="/metrics", tags=["Metrics"])


@router.get("/{experiment_id}", response_model=List[MetricPoint])
def get_experiment_metrics(experiment_id: int, db: Session = Depends(get_db)):
    """Returns chronological metric time series for an experiment."""
    metrics = (
        db.query(TrainingMetric)
        .filter(TrainingMetric.experiment_id == experiment_id)
        .order_by(TrainingMetric.step.asc())
        .all()
    )
    return [
        MetricPoint(
            step=m.step,
            episode=m.episode,
            actor_loss=m.actor_loss or 0.0,
            critic_loss=m.critic_loss or 0.0,
            gate_loss=m.gate_loss or 0.0,
            entropy=m.entropy or 0.0,
            mean_reward=m.mean_reward or 0.0,
            comm_frequency=m.comm_frequency or 0.0,
            comm_reduction_pct=m.comm_reduction_pct or 0.0
        )
        for m in metrics
    ]


@router.get("/{experiment_id}/export")
def export_metrics_csv(experiment_id: int, db: Session = Depends(get_db)):
    """Exports raw metric series as CSV for academic publication / matplotlib."""
    csv_data = ExperimentManager.export_metrics_csv(db, experiment_id)
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=experiment_{experiment_id}_metrics.csv"}
    )
