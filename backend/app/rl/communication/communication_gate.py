"""
Learnable Communication Gate.
Determines whether an agent should transmit a message at step t.
Conditioned on local state h_i^t, observation change Δo_i^t, and coordination indicators q_i^t.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
from torch.distributions import Bernoulli

from backend.app.rl.common.networks import init_weights


class CommunicationGate(nn.Module):
    """
    Learnable communication gate module.
    Outputs the probability of transmitting a message:
        p_i^t = σ(W_g [h_i^t, Δo_i^t, q_i^t] + b_g)
    """

    def __init__(
        self,
        feature_dim: int,
        delta_obs_dim: int = 1,
        coord_dim: int = 3,
        hidden_dim: int = 32,
        eval_threshold: float = 0.5,
        init_bias: float = -0.5  # Slight negative bias encouraging sparse communication initially
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.delta_obs_dim = delta_obs_dim
        self.coord_dim = coord_dim
        self.eval_threshold = eval_threshold

        input_dim = feature_dim + delta_obs_dim + coord_dim

        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.apply(init_weights)

        # Set initial bias on the output linear layer
        last_linear = self.gate_net[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.constant_(last_linear.bias.data, init_bias)

    def forward(
        self,
        features: torch.Tensor,
        delta_obs: torch.Tensor,
        coord_features: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes gating probability and binary transmission decision.
        Args:
            features: Local feature vector (..., feature_dim)
            delta_obs: Observation differential (..., delta_obs_dim)
            coord_features: Coordination indicators (..., coord_dim)
            deterministic: If True, uses threshold instead of Bernoulli sampling
        Returns:
            decisions: Binary float tensor (..., 1) indicating 1.0 (send) or 0.0 (silent)
            probs: Gating probabilities (..., 1) in [0, 1]
            log_probs: Log-probabilities of sampled decisions for policy gradient update
        """
        # Ensure correct tensor dimensions
        if delta_obs.dim() == 1:
            delta_obs = delta_obs.unsqueeze(-1)
        if coord_features.dim() == 1:
            coord_features = coord_features.unsqueeze(-1)

        gate_input = torch.cat([features, delta_obs, coord_features], dim=-1)
        logits = self.gate_net(gate_input)
        probs = torch.sigmoid(logits)

        dist = Bernoulli(probs=probs)

        if deterministic:
            decisions = (probs >= self.eval_threshold).float()
            log_probs = dist.log_prob(decisions)
        else:
            decisions = dist.sample()
            log_probs = dist.log_prob(decisions)

        return decisions, probs, log_probs

    def evaluate_gate(
        self,
        features: torch.Tensor,
        delta_obs: torch.Tensor,
        coord_features: torch.Tensor,
        decisions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluates gate decisions for policy gradient loss computation.
        Returns:
            log_probs: Log probabilities of past decisions
            entropy: Gate entropy
        """
        if delta_obs.dim() == 1:
            delta_obs = delta_obs.unsqueeze(-1)
        if coord_features.dim() == 1:
            coord_features = coord_features.unsqueeze(-1)

        gate_input = torch.cat([features, delta_obs, coord_features], dim=-1)
        logits = self.gate_net(gate_input)
        probs = torch.sigmoid(logits)
        dist = Bernoulli(probs=probs)

        log_probs = dist.log_prob(decisions)
        entropy = dist.entropy()
        return log_probs, entropy
