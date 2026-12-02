"""
Experiment Manager.
Handles database queries, run comparisons, and metrics formatting for research dashboards.
"""

from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import io
import csv

from backend.app.db.models import Experiment, TrainingMetric, EvaluationResult, ModelCheckpoint
from backend.app.schemas.experiment import (
    ExperimentResponse,
    ExperimentDetailResponse,
    ExperimentCompareItem,
    ExperimentCompareResponse
)


class ExperimentManager:
    """
    CRUD and analytics service for MARL experiments and comparative studies.
    """

    @staticmethod
    def list_experiments(
        db: Session,
        skip: int = 0,
        limit: int = 50,
        status: Optional[str] = None
    ) -> List[Experiment]:
        """Lists saved experiments sorted by creation date descending."""
        query = db.query(Experiment)
        if status:
            query = query.filter(Experiment.status == status)
        return query.order_by(Experiment.created_at.desc()).offset(skip).limit(limit).all()

    @staticmethod
    def get_experiment_details(db: Session, experiment_id: int) -> Optional[Dict[str, Any]]:
        """Returns full details including evaluation summaries and checkpoint counts."""
        exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not exp:
            return None

        metrics_count = db.query(TrainingMetric).filter(TrainingMetric.experiment_id == experiment_id).count()
        checkpoints_count = db.query(ModelCheckpoint).filter(ModelCheckpoint.experiment_id == experiment_id).count()
        eval_result = db.query(EvaluationResult).filter(EvaluationResult.experiment_id == experiment_id).first()

        eval_summary = None
        if eval_result:
            eval_summary = {
                "success_rate": eval_result.success_rate,
                "mean_return": eval_result.mean_return,
                "total_messages": eval_result.total_messages,
                "total_bytes": eval_result.total_bytes,
                "collision_rate": eval_result.collision_rate,
                "completion_time": eval_result.completion_time
            }

        return {
            "id": exp.id,
            "name": exp.name,
            "description": exp.description,
            "algorithm_name": exp.algorithm_name,
            "environment_name": exp.environment_name,
            "status": exp.status,
            "num_agents": exp.num_agents,
            "random_seed": exp.random_seed,
            "max_episodes": exp.max_episodes,
            "created_at": exp.created_at,
            "finished_at": exp.finished_at,
            "duration_seconds": exp.duration_seconds,
            "metrics_count": metrics_count,
            "checkpoints_count": checkpoints_count,
            "evaluation_summary": eval_summary
        }

    @staticmethod
    def compare_experiments(db: Session, experiment_ids: List[int]) -> ExperimentCompareResponse:
        """
        Builds side-by-side comparison tables and Recharts-compatible multi-run metric curves.
        """
        experiments = db.query(Experiment).filter(Experiment.id.in_(experiment_ids)).all()
        items: List[ExperimentCompareItem] = []

        for exp in experiments:
            eval_res = db.query(EvaluationResult).filter(EvaluationResult.experiment_id == exp.id).first()
            last_metric = (
                db.query(TrainingMetric)
                .filter(TrainingMetric.experiment_id == exp.id)
                .order_by(TrainingMetric.step.desc())
                .first()
            )

            success_rate = eval_res.success_rate if eval_res else 0.0
            mean_return = eval_res.mean_return if eval_res else (last_metric.mean_reward if last_metric else 0.0)
            total_messages = eval_res.total_messages if eval_res else 0
            total_bytes = eval_res.total_bytes if eval_res else 0
            collision_rate = eval_res.collision_rate if eval_res else 0.0
            completion_time = eval_res.completion_time if eval_res else 0.0
            comm_reduction = last_metric.comm_reduction_pct if last_metric else 0.0

            items.append(ExperimentCompareItem(
                experiment_id=exp.id,
                name=exp.name,
                algorithm=exp.algorithm_name,
                status=exp.status,
                success_rate=round(success_rate, 2),
                mean_return=round(mean_return, 3),
                total_messages=total_messages,
                total_bytes=total_bytes,
                collision_rate=round(collision_rate, 2),
                completion_time=round(completion_time, 2),
                comm_reduction_pct=round(comm_reduction, 2)
            ))

        # Build combined multi-run metric curves for Recharts
        metric_curves: Dict[str, List[Dict[str, Any]]] = {
            "mean_reward": [],
            "comm_reduction_pct": [],
            "actor_loss": []
        }

        # Query metrics across all compared experiments
        for metric_name in metric_curves.keys():
            step_map: Dict[int, Dict[str, Any]] = {}
            for exp in experiments:
                metrics = (
                    db.query(TrainingMetric)
                    .filter(TrainingMetric.experiment_id == exp.id)
                    .order_by(TrainingMetric.step.asc())
                    .all()
                )
                for m in metrics:
                    step = m.step
                    val = getattr(m, metric_name, None)
                    if step not in step_map:
                        step_map[step] = {"step": step}
                    step_map[step][f"exp_{exp.id}"] = val

            metric_curves[metric_name] = sorted(step_map.values(), key=lambda x: x["step"])

        return ExperimentCompareResponse(experiments=items, metric_curves=metric_curves)

    @staticmethod
    def export_metrics_csv(db: Session, experiment_id: int) -> str:
        """Exports time-series metrics to CSV format for academic plotting."""
        metrics = (
            db.query(TrainingMetric)
            .filter(TrainingMetric.experiment_id == experiment_id)
            .order_by(TrainingMetric.step.asc())
            .all()
        )
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "step", "episode", "actor_loss", "critic_loss",
            "gate_loss", "entropy", "mean_reward", "comm_frequency", "comm_reduction_pct"
        ])
        for m in metrics:
            writer.writerow([
                m.step, m.episode, m.actor_loss, m.critic_loss,
                m.gate_loss, m.entropy, m.mean_reward, m.comm_frequency, m.comm_reduction_pct
            ])
        return output.getvalue()
