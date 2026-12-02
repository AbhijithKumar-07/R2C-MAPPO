"""
Neural Network Architectures for Multi-Agent Reinforcement Learning.
Provides Actor (Policy) and Critic (Value) networks with orthogonal initialization.
"""

from typing import Tuple, List, Optional
import torch
import torch.nn as nn
from torch.distributions import Categorical


def init_weights(m: nn.Module, gain: float = 1.414) -> None:
    """Applies orthogonal initialization to linear layer weights."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


class ActorNetwork(nn.Module):
    """
    Decentralized Actor Network.
    Maps local observation o_i -> action distribution logits.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        layers: List[nn.Module] = []
        in_dim = obs_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.action_head = nn.Linear(hidden_dim, action_dim)

        self.apply(init_weights)
        init_weights(self.action_head, gain=0.01)  # Small gain for policy head

    def forward(self, obs: torch.Tensor) -> Categorical:
        """
        Computes action distribution from observation.
        Args:
            obs: Tensor of shape (..., obs_dim)
        Returns:
            Categorical action distribution
        """
        features = self.feature_extractor(obs)
        logits = self.action_head(features)
        return Categorical(logits=logits)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluates actions for PPO policy loss computation.
        Returns:
            log_probs: Tensor of shape (...)
            entropy: Tensor of shape (...)
        """
        dist = self.forward(obs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy


class CriticNetwork(nn.Module):
    """
    Critic Network (Value Estimator).
    Can be used as:
    - Decentralized Critic in IPPO (input: local observation o_i)
    - Centralized Critic in MAPPO (input: global state s^t)
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2
    ):
        super().__init__()
        self.state_dim = state_dim

        layers: List[nn.Module] = []
        in_dim = state_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.value_head = nn.Linear(hidden_dim, 1)

        self.apply(init_weights)
        init_weights(self.value_head, gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Computes state value V(s).
        Args:
            state: Tensor of shape (..., state_dim)
        Returns:
            Value estimate of shape (..., 1)
        """
        features = self.feature_extractor(state)
        value = self.value_head(features)
        return value
