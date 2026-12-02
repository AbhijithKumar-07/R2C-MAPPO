"""
Message Encoder for Multi-Agent Communication.
Projects local agent observations/features into compact continuous message vectors.
Computes application payload and protocol overhead bytes.
"""

from typing import Tuple
import torch
import torch.nn as nn

from backend.app.rl.common.networks import init_weights


class MessageEncoder(nn.Module):
    """
    Encodes an agent's local feature vector into a compact message vector z_i.
    Maintains strict payload byte accounting for communication cost optimization.
    """

    def __init__(
        self,
        feature_dim: int,
        message_dim: int = 8,
        header_bytes: int = 16
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.message_dim = message_dim
        self.header_bytes = header_bytes

        # Compact linear projection with LayerNorm
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, message_dim),
            nn.LayerNorm(message_dim),
            nn.Tanh()
        )
        self.apply(init_weights)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Projects features into compact message embeddings.
        Args:
            features: Tensor of shape (..., feature_dim)
        Returns:
            Message tensor of shape (..., message_dim)
        """
        return self.encoder(features)

    @property
    def payload_bytes(self) -> int:
        """
        Returns total bytes per message:
        Payload (message_dim * 4 bytes for float32) + protocol header bytes.
        """
        return (self.message_dim * 4) + self.header_bytes
