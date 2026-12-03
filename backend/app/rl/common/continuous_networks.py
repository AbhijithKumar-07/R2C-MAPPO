"""
Continuous-Control Neural Network Primitives for Warehouse MARL.
Provides RunningMeanStd normalization, Continuous Gaussian Actor, Centralized Critic,
and Recurrent Feature Encoder with orthogonal initialization.
"""

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from backend.app.rl.common.networks import init_weights


class RunningMeanStd:
    """Welford online observation/state normalizer persisted in checkpoints."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip = clip

    def update(self, x: np.ndarray) -> None:
        if x.size == 0:
            return
        x_flat = x.reshape(-1, *self.mean.shape).astype(np.float64)
        batch_mean = np.mean(x_flat, axis=0)
        batch_var = np.var(x_flat, axis=0)
        batch_count = x_flat.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m_2 / tot_count
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: np.ndarray, update: bool = False) -> np.ndarray:
        if update:
            self.update(x)
        normed = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
            "clip": float(self.clip),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])
        self.clip = float(state.get("clip", 10.0))


class ContinuousActor(nn.Module):
    """
    Continuous 2D movement policy with bounded tanh mean and learned log_std.
    Supports both communication-free (IPPO/MAPPO) and communication-conditioned inputs.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 128,
        init_log_std: float = -0.5,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.action_dim = action_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

        self.apply(init_weights)
        init_weights(self.mean_head, gain=0.01)

    def forward(self, x: torch.Tensor) -> Normal:
        h = self.net(x)
        mean = torch.tanh(self.mean_head(h))
        log_std = torch.clamp(self.log_std, min=-3.0, max=0.5)
        std = torch.exp(log_std).expand_as(mean)
        return Normal(mean, std)

    def act(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(x)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate_actions(
        self,
        x: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(x)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class CentralizedValueCritic(nn.Module):
    """CTDE Centralized (or IPPO Decentralized) Value Network."""

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(init_weights)
        init_weights(self.net[-1], gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)
