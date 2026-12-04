"""
R2C-MAPPO Component 1b: Interaction-Risk Estimator.
Extracts deterministic local kinematic risk features (TTC, min separation, LiDAR clearance,
closure proximity) from decentralized observations and predicts calibrated interaction risk
plus uncertainty via a lightweight learnable head.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn

from backend.app.envs.sensors import compute_pairwise_ttc
from backend.app.rl.common.networks import init_weights


def extract_local_risk_features(obs: torch.Tensor, smooth_urgency: bool = False) -> torch.Tensor:
    """
    Extracts local risk indicators from the structured local observation (sensors.py):
    Last 4 indices of `obs` are [min_mate_dist_norm, min_ttc_norm, min_lidar_dist, closure_near],
    plus own speed magnitude from obs[:, 0:2] and hazard presence from obs[:, -13].
    Returns tensor of shape (B, 6).
    """
    own_speed = torch.norm(obs[:, 0:2], dim=-1, keepdim=True)
    risk_tail = obs[:, -4:]  # (B, 4): mate_dist, ttc, min_lidar, closure_near
    min_clear = torch.minimum(risk_tail[:, 0:1], risk_tail[:, 2:3])
    if smooth_urgency:
        # Smooth monotonic urgency handles z-scored observations (< 0 when closer than mean) without plateauing at 1.0
        urgency = torch.sigmoid(-min_clear)
    else:
        urgency = 1.0 - torch.clamp(min_clear, 0.0, 1.0)
    return torch.cat([risk_tail, own_speed, urgency], dim=-1)


class InteractionRiskEstimator(nn.Module):
    """
    Estimates local interaction risk R_i(t) in [0, 1] and epistemic uncertainty sigma_i(t) in [0, 1].
    Trained via auxiliary BCE/MSE loss on realized collision/near-miss indicators during CTDE training.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        risk_feat_dim: int = 6,
        use_risk_estimator: bool = True,
        smooth_urgency: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.risk_feat_dim = risk_feat_dim
        self.use_risk_estimator = use_risk_estimator
        self.smooth_urgency = smooth_urgency

        self.net = nn.Sequential(
            nn.Linear(hidden_dim + risk_feat_dim, 32),
            nn.LayerNorm(32),
            nn.Tanh(),
            nn.Linear(32, 2),
        )
        self.apply(init_weights)

    def forward(self, latent: torch.Tensor, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            risk_score: (B, 1) in [0, 1]
            risk_uncertainty: (B, 1) in [0, 1]
            risk_feats: (B, risk_feat_dim)
        """
        risk_feats = extract_local_risk_features(obs, smooth_urgency=self.smooth_urgency)
        if not self.use_risk_estimator:
            zeros = torch.zeros(obs.shape[0], 1, dtype=torch.float32, device=obs.device)
            return zeros, zeros, risk_feats

        out = self.net(torch.cat([latent, risk_feats], dim=-1))
        risk_score = torch.sigmoid(out[:, 0:1])
        risk_uncertainty = torch.sigmoid(out[:, 1:2])
        return risk_score, risk_uncertainty, risk_feats

    @staticmethod
    def compute_pairwise_risk_scalar(
        sender_pos: np.ndarray,
        sender_vel: np.ndarray,
        receiver_pos: np.ndarray,
        receiver_vel: np.ndarray,
        combined_radius: float = 0.08,
        sensor_range: float = 0.65,
    ) -> Tuple[float, float]:
        """
        Computes deterministic pairwise interaction risk R_ij in [0, 1] and normalized distance
        using ONLY sender's locally observable or cached estimate of neighbor j.
        """
        rel_pos = receiver_pos - sender_pos
        rel_vel = receiver_vel - sender_vel
        dist = float(np.linalg.norm(rel_pos))
        closing_speed, ttc, d_min = compute_pairwise_ttc(rel_pos, rel_vel, combined_radius, horizon=20.0)

        dist_risk = float(np.clip(1.0 - dist / max(sensor_range, 1e-4), 0.0, 1.0))
        ttc_risk = float(np.exp(-0.35 * ttc)) if closing_speed > 0.0 else 0.0
        dmin_risk = float(np.clip(1.0 - d_min / (combined_radius * 3.0), 0.0, 1.0))
        risk_ij = float(np.clip(0.45 * dist_risk + 0.35 * ttc_risk + 0.20 * dmin_risk, 0.0, 1.0))
        return risk_ij, float(np.clip(dist / max(sensor_range * 2.0, 1e-4), 0.0, 1.0))
