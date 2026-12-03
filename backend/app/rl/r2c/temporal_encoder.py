"""
R2C-MAPPO Component 1a: Temporal Context Encoder.
Uses a compact GRU over local observations to maintain per-agent temporal latent state z_i^t
without leaking global state across robots. Supports ablation toggle `use_temporal_gru`.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn

from backend.app.rl.common.networks import init_weights


class TemporalContextEncoder(nn.Module):
    """Compact recurrent (GRU), feedforward, or residual-MLP local observation encoder."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 64,
        use_temporal_gru: bool = True,
        use_residual_mlp: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.use_temporal_gru = use_temporal_gru
        self.use_residual_mlp = use_residual_mlp

        self.obs_embed = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        if use_temporal_gru:
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.Tanh(),
            )
        self.apply(init_weights)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def forward(self, obs: torch.Tensor, prev_hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: (B, obs_dim)
            prev_hidden: (B, hidden_dim)
        Returns:
            latent: (B, hidden_dim)
            next_hidden: (B, hidden_dim)
        """
        emb = self.obs_embed(obs)
        if self.use_temporal_gru:
            next_h = self.gru(emb, prev_hidden)
            return next_h, next_h
        latent = self.ffn(emb)
        if self.use_residual_mlp:
            latent = torch.tanh(latent + emb)
        return latent, prev_hidden
