"""
R2C-MAPPO Message Encoder & AoI-Aware Stale-State Context Fusion (Components 4 & 5).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from backend.app.rl.common.networks import init_weights


class R2CMessageEncoder(nn.Module):
    """Encodes temporal latent z_i^t (or compact raw sender state) into bounded payload with explicit byte size."""

    def __init__(
        self,
        hidden_dim: int = 64,
        message_dim: int = 12,
        header_bytes: int = 16,
        aux_target_dim: int = 8,
        raw_feat_dim: int = 12,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.message_dim = message_dim
        self.header_bytes = header_bytes
        self.aux_target_dim = aux_target_dim
        self.raw_feat_dim = raw_feat_dim

        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, message_dim),
            nn.LayerNorm(message_dim),
            nn.Tanh(),
        )
        # Re-encoder for cached compact raw sender state (avoids encoder weight drift across AoI)
        self.raw_encoder = nn.Sequential(
            nn.Linear(raw_feat_dim, 32),
            nn.LayerNorm(32),
            nn.Tanh(),
            nn.Linear(32, message_dim),
            nn.LayerNorm(message_dim),
            nn.Tanh(),
        )
        # Training-only auxiliary decoder so message_encoder receives direct kinematic/intent/risk gradients
        self.aux_decoder = nn.Sequential(
            nn.Linear(message_dim, 32),
            nn.Tanh(),
            nn.Linear(32, aux_target_dim),
        )
        self.apply(init_weights)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.encoder(latent)

    def encode_raw(self, raw_sender_feats: torch.Tensor) -> torch.Tensor:
        return self.raw_encoder(raw_sender_feats)

    def decode_aux(self, msg: torch.Tensor) -> torch.Tensor:
        return self.aux_decoder(msg)

    @property
    def payload_bytes(self) -> int:
        # message floats (4 bytes each) + kinematic summary [px,py,vx,vy] (16 bytes) + header
        return (self.message_dim * 4) + 16 + self.header_bytes


class StaleStateContextProjector(nn.Module):
    """
    Fuses receiver-side AoI-weighted cached message vector with explicit freshness,
    uncertainty, cache-validity, local link-reliability, and optional predicted relative kinematics.
    """

    def __init__(
        self,
        message_dim: int = 12,
        context_dim: int = 16,
        use_aoi_features: bool = True,
        kinematic_dim: int = 0,
        use_deep_projector: bool = False,
    ):
        super().__init__()
        self.message_dim = message_dim
        self.kinematic_dim = max(int(kinematic_dim), 0)
        self.raw_context_dim = message_dim + 4 + self.kinematic_dim
        self.context_dim = context_dim
        self.use_aoi_features = use_aoi_features
        self.use_deep_projector = bool(use_deep_projector)

        if self.use_deep_projector:
            hid = max(context_dim, 32)
            self.proj = nn.Sequential(
                nn.Linear(self.raw_context_dim, hid),
                nn.LayerNorm(hid),
                nn.Tanh(),
                nn.Linear(hid, context_dim),
                nn.LayerNorm(context_dim),
                nn.Tanh(),
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(self.raw_context_dim, context_dim),
                nn.LayerNorm(context_dim),
                nn.Tanh(),
            )
        self.apply(init_weights)

    def forward(self, raw_comm_context: torch.Tensor) -> torch.Tensor:
        if not self.use_aoi_features:
            masked = raw_comm_context.clone()
            # Zero out AoI and uncertainty summary columns (indices message_dim, message_dim+1)
            masked[:, self.message_dim : self.message_dim + 2] = 0.0
            return self.proj(masked)
        return self.proj(raw_comm_context)
