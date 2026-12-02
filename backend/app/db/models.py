"""
SQLAlchemy ORM Data Models for MARL Experiments, Metrics, Evaluations, and Checkpoints.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, Text, Boolean, DateTime, ForeignKey, Index
)
from sqlalchemy.orm import relationship

from backend.app.db.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Experiment(Base):
    """Represents a discrete MARL training and evaluation experiment."""
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False, index=True)
    description = Column(Text, nullable=True)
    algorithm_name = Column(String(64), nullable=False, index=True)
    environment_name = Column(String(64), nullable=False, default="cooperative_world_2d")
    status = Column(String(32), nullable=False, default="idle", index=True)  # idle, training, completed, failed
    num_agents = Column(Integer, nullable=False, default=3)
    random_seed = Column(Integer, nullable=False, default=42)
    max_episodes = Column(Integer, nullable=False, default=100)
    config_json = Column(Text, nullable=True)  # Serialized hyperparameter dictionary

    created_at = Column(DateTime, default=utc_now, nullable=False)
    finished_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True, default=0.0)

    # Relationships
    metrics = relationship("TrainingMetric", back_populates="experiment", cascade="all, delete-orphan")
    evaluations = relationship("EvaluationResult", back_populates="experiment", cascade="all, delete-orphan")
    checkpoints = relationship("ModelCheckpoint", back_populates="experiment", cascade="all, delete-orphan")


class TrainingMetric(Base):
    """Time-series telemetry logged during policy training."""
    __tablename__ = "training_metrics"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    step = Column(Integer, nullable=False, index=True)
    episode = Column(Integer, nullable=False)

    actor_loss = Column(Float, nullable=True)
    critic_loss = Column(Float, nullable=True)
    gate_loss = Column(Float, nullable=True)
    entropy = Column(Float, nullable=True)
    mean_reward = Column(Float, nullable=True)
    comm_frequency = Column(Float, nullable=True)
    comm_reduction_pct = Column(Float, nullable=True)

    created_at = Column(DateTime, default=utc_now, nullable=False)

    experiment = relationship("Experiment", back_populates="metrics")

    __table_args__ = (
        Index("idx_metric_exp_step", "experiment_id", "step"),
    )


class EvaluationResult(Base):
    """Standardized benchmark evaluation summary across seeds."""
    __tablename__ = "evaluation_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    seed = Column(Integer, nullable=False)

    success_rate = Column(Float, nullable=False)       # 0.0 - 100.0%
    mean_return = Column(Float, nullable=False)        # Cumulative team return
    total_messages = Column(Integer, nullable=False)    # Message deliveries / episode
    total_bytes = Column(Integer, nullable=False)       # Application bytes / episode
    collision_rate = Column(Float, nullable=False)     # Collisions per 1,000 steps
    completion_time = Column(Float, nullable=False)    # Mean steps to target coverage

    created_at = Column(DateTime, default=utc_now, nullable=False)

    experiment = relationship("Experiment", back_populates="evaluations")


class ModelCheckpoint(Base):
    """Metadata pointing to serialized PyTorch model checkpoint files."""
    __tablename__ = "model_checkpoints"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    step = Column(Integer, nullable=False)
    file_path = Column(String(512), nullable=False)
    best_reward = Column(Float, nullable=True)
    file_size_bytes = Column(Integer, nullable=False, default=0)

    created_at = Column(DateTime, default=utc_now, nullable=False)

    experiment = relationship("Experiment", back_populates="checkpoints")
