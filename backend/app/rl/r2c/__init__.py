"""
R2C-MAPPO (Reliability- and Risk-Aware Communication-Efficient MAPPO) package.
"""

from backend.app.rl.r2c.event_trigger import RiskInfoEventTrigger
from backend.app.rl.r2c.r2c_mappo import R2CConfig, R2CMAPPOPolicy
from backend.app.rl.r2c.recipient_router import ReliabilityAwareAdaptiveRouter
from backend.app.rl.r2c.risk_estimator import InteractionRiskEstimator, extract_local_risk_features
from backend.app.rl.r2c.stale_state_estimator import R2CMessageEncoder, StaleStateContextProjector
from backend.app.rl.r2c.temporal_encoder import TemporalContextEncoder

__all__ = [
    "R2CConfig",
    "R2CMAPPOPolicy",
    "TemporalContextEncoder",
    "InteractionRiskEstimator",
    "extract_local_risk_features",
    "RiskInfoEventTrigger",
    "ReliabilityAwareAdaptiveRouter",
    "R2CMessageEncoder",
    "StaleStateContextProjector",
]
