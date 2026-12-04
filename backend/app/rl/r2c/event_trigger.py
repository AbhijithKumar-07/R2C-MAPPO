"""
R2C-MAPPO Component 2: Risk- and Information-Aware Event Trigger.
Learns a Bernoulli transmission trigger conditioned on temporal state z_i^t,
estimated interaction risk, observation novelty, neighbor AoI/uncertainty,
and local link reliability, with optional cooldown constraints.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
from torch.distributions import Bernoulli

from backend.app.rl.common.networks import init_weights


class RiskInfoEventTrigger(nn.Module):
    """
    Bernoulli event-trigger policy head for when agent i should attempt transmission.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        trigger_extra_dim: int = 7,
        init_bias: float = 0.35,
        min_cooldown_steps: int = 0,
        use_event_trigger: bool = True,
        risk_prior_coef: float = 0.0,
        risk_prior_ref: float = 0.25,
        eval_threshold: float = 0.5,
        use_sender_need: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_sender_need = bool(use_sender_need)
        self.trigger_extra_dim = 10 if self.use_sender_need else trigger_extra_dim
        self.min_cooldown_steps = max(int(min_cooldown_steps), 0)
        self.use_event_trigger = use_event_trigger
        self.risk_prior_coef = float(risk_prior_coef)
        self.risk_prior_ref = float(risk_prior_ref)
        self.eval_threshold = float(eval_threshold)

        self.net = nn.Sequential(
            nn.Linear(hidden_dim + self.trigger_extra_dim, 32),
            nn.LayerNorm(32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.apply(init_weights)
        last = self.net[-1]
        if isinstance(last, nn.Linear):
            init_weights(last, gain=0.01)
            nn.init.constant_(last.bias.data, init_bias)

    def build_input(
        self,
        latent: torch.Tensor,
        risk_score: torch.Tensor,
        risk_uncertainty: torch.Tensor,
        delta_obs: torch.Tensor,
        mean_aoi_norm: torch.Tensor,
        mean_uncertainty: torch.Tensor,
        mean_link_rel: torch.Tensor,
        cooldown_ready: torch.Tensor,
        sender_need_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        novelty = torch.clamp(delta_obs, 0.0, 5.0) / 5.0
        parts = [
            risk_score,
            risk_uncertainty,
            novelty,
            mean_aoi_norm,
            mean_uncertainty,
            mean_link_rel,
            cooldown_ready,
        ]
        if self.use_sender_need:
            if sender_need_feats is None:
                sender_need_feats = torch.zeros(latent.shape[0], 3, dtype=torch.float32, device=latent.device)
            parts.append(sender_need_feats)
        extra = torch.cat(parts, dim=-1)
        return torch.cat([latent, extra], dim=-1)

    def forward(
        self,
        latent: torch.Tensor,
        risk_score: torch.Tensor,
        risk_uncertainty: torch.Tensor,
        delta_obs: torch.Tensor,
        mean_aoi_norm: torch.Tensor,
        mean_uncertainty: torch.Tensor,
        mean_link_rel: torch.Tensor,
        cooldown_ready: torch.Tensor,
        deterministic: bool = False,
        eval_threshold: float | None = None,
        sender_need_feats: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            decisions: (B, 1) float {0.0, 1.0}
            probs: (B, 1)
            log_probs: (B, 1)
            entropy: (B, 1)
        """
        B = latent.shape[0]
        if not self.use_event_trigger:
            ones = torch.ones(B, 1, dtype=torch.float32, device=latent.device)
            zeros = torch.zeros(B, 1, dtype=torch.float32, device=latent.device)
            return ones, ones, zeros, zeros

        inp = self.build_input(
            latent, risk_score, risk_uncertainty, delta_obs,
            mean_aoi_norm, mean_uncertainty, mean_link_rel, cooldown_ready,
            sender_need_feats=sender_need_feats,
        )
        logits = self.net(inp)
        if self.risk_prior_coef != 0.0:
            logits = logits + self.risk_prior_coef * (risk_score - self.risk_prior_ref)
        probs = torch.clamp(torch.sigmoid(logits), 1e-4, 1.0 - 1e-4)
        dist = Bernoulli(probs=probs)

        thresh = self.eval_threshold if eval_threshold is None else float(eval_threshold)
        if deterministic:
            decisions = (probs >= thresh).float()
        else:
            decisions = dist.sample()

        # Cooldown constraint overrides decision to 0 and zeroes policy log-prob
        if self.min_cooldown_steps > 0:
            decisions = decisions * cooldown_ready
            log_probs = dist.log_prob(decisions) * cooldown_ready
            entropy = dist.entropy() * cooldown_ready
        else:
            log_probs = dist.log_prob(decisions)
            entropy = dist.entropy()

        return decisions, probs, log_probs, entropy

    def evaluate_actions(
        self,
        latent: torch.Tensor,
        risk_score: torch.Tensor,
        risk_uncertainty: torch.Tensor,
        delta_obs: torch.Tensor,
        mean_aoi_norm: torch.Tensor,
        mean_uncertainty: torch.Tensor,
        mean_link_rel: torch.Tensor,
        cooldown_ready: torch.Tensor,
        decisions: torch.Tensor,
        sender_need_feats: torch.Tensor | None = None,
        return_probs: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        if not self.use_event_trigger:
            zeros = torch.zeros(latent.shape[0], dtype=torch.float32, device=latent.device)
            if return_probs:
                return zeros, zeros, torch.ones_like(zeros)
            return zeros, zeros

        inp = self.build_input(
            latent, risk_score, risk_uncertainty, delta_obs,
            mean_aoi_norm, mean_uncertainty, mean_link_rel, cooldown_ready,
            sender_need_feats=sender_need_feats,
        )
        logits = self.net(inp)
        if self.risk_prior_coef != 0.0:
            logits = logits + self.risk_prior_coef * (risk_score - self.risk_prior_ref)
        probs = torch.clamp(torch.sigmoid(logits), 1e-4, 1.0 - 1e-4)
        dist = Bernoulli(probs=probs)
        dec_col = decisions.unsqueeze(-1) if decisions.dim() == 1 else decisions
        log_probs = (dist.log_prob(dec_col) * cooldown_ready).squeeze(-1)
        entropy = (dist.entropy() * cooldown_ready).squeeze(-1)
        if return_probs:
            return log_probs, entropy, probs.squeeze(-1)
        return log_probs, entropy
