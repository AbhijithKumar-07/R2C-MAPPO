"""
R2C-MAPPO Component 3: Reliability-Aware Recipient Selection & Adaptive Top-K Routing.
Strictly decentralized: scores candidate neighbors using ONLY sender-side local/cached
features (pairwise risk, distance, AoI need, uncertainty, causal ACK link reliability).
Supports adaptive K in {0, ..., K_max}, sequential without-replacement sampling,
exact conditional log-probabilities for PPO, and variable fleet sizes via candidate masks.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
from torch.distributions import Categorical

from backend.app.rl.common.networks import init_weights


class ReliabilityAwareAdaptiveRouter(nn.Module):
    """
    Selects K_i^t in {0..K_max} recipients and samples ordered recipients without replacement
    from eligible candidates using decentralized pairwise scores.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        cand_feat_dim: int = 6,
        max_recipients: int = 3,
        use_adaptive_topk: bool = True,
        use_link_reliability: bool = True,
        fixed_k: int = 1,
        broadcast_mode: bool = False,
        min_k_when_triggered: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cand_feat_dim = cand_feat_dim
        self.max_recipients = max(int(max_recipients), 1)
        self.use_adaptive_topk = use_adaptive_topk
        self.use_link_reliability = use_link_reliability
        self.fixed_k = max(int(fixed_k), 0)
        self.broadcast_mode = broadcast_mode
        self.min_k_when_triggered = max(int(min_k_when_triggered), 0)

        # Pairwise candidate scorer: [z_i, cand_feat_ij] -> scalar score S_ij
        self.pair_scorer = nn.Sequential(
            nn.Linear(hidden_dim + cand_feat_dim, 32),
            nn.LayerNorm(32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Adaptive K head: [z_i, max_risk, mean_rel, mean_unc, mean_aoi] -> logits over {0..K_max}
        self.count_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, 32),
            nn.LayerNorm(32),
            nn.Tanh(),
            nn.Linear(32, self.max_recipients + 1),
        )
        self.apply(init_weights)
        init_weights(self.pair_scorer[-1], gain=0.01)
        init_weights(self.count_head[-1], gain=0.01)

    def _prepare_cand_feats(self, cand_feats: torch.Tensor) -> torch.Tensor:
        if self.use_link_reliability:
            return cand_feats
        # Ablation: zero out causal link reliability & recency features (indices 4, 5)
        out = cand_feats.clone()
        out[..., 4:6] = 1.0
        return out

    def compute_pair_logits(
        self,
        latent: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_masks: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            latent: (B, hidden_dim)
            cand_feats: (B, N_max, cand_feat_dim)
            cand_masks: (B, N_max) {0.0, 1.0}
        Returns:
            logits: (B, N_max) masked with -1e9 where invalid
        """
        B, N, _ = cand_feats.shape
        feats = self._prepare_cand_feats(cand_feats)
        lat_exp = latent.unsqueeze(1).expand(B, N, self.hidden_dim)
        scores = self.pair_scorer(torch.cat([lat_exp, feats], dim=-1)).squeeze(-1)
        scores = scores.masked_fill(cand_masks < 0.5, -1e9)
        return scores

    def compute_count_dist(
        self,
        latent: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_masks: torch.Tensor,
    ) -> Categorical:
        feats = self._prepare_cand_feats(cand_feats)
        valid_count = torch.clamp(cand_masks.sum(dim=-1, keepdim=True), min=1.0)
        masked_feats = feats * cand_masks.unsqueeze(-1)
        max_risk = (masked_feats[..., 0]).max(dim=-1, keepdim=True).values
        mean_aoi = masked_feats[..., 2].sum(dim=-1, keepdim=True) / valid_count
        mean_unc = masked_feats[..., 3].sum(dim=-1, keepdim=True) / valid_count
        mean_rel = masked_feats[..., 4].sum(dim=-1, keepdim=True) / valid_count

        inp = torch.cat([latent, max_risk, mean_rel, mean_unc, mean_aoi], dim=-1)
        logits = self.count_head(inp)

        # Mask K values greater than available eligible candidates (and < min_k when enabled)
        avail = cand_masks.sum(dim=-1, keepdim=True)  # (B, 1)
        k_grid = torch.arange(self.max_recipients + 1, device=latent.device).unsqueeze(0)
        logits = logits.masked_fill(k_grid > avail, -1e9)
        if self.min_k_when_triggered > 0:
            min_req = torch.clamp(avail, max=float(self.min_k_when_triggered))
            logits = logits.masked_fill(k_grid < min_req, -1e9)
        return Categorical(logits=logits)

    def sample_routing(
        self,
        latent: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_masks: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples K_i^t and ordered recipient indices (without replacement) for batch B.
        Returns:
            k_decisions: (B,) int64
            k_log_probs: (B,) float32
            recipient_slots: (B, K_max) int64 (-1 padded)
            recipient_log_probs: (B,) float32
        """
        B, N, _ = cand_feats.shape
        device = latent.device
        avail = cand_masks.sum(dim=-1).long()

        if self.broadcast_mode:
            k_decisions = torch.clamp(avail, max=self.max_recipients)
            k_log_probs = torch.zeros(B, dtype=torch.float32, device=device)
        elif self.use_adaptive_topk:
            k_dist = self.compute_count_dist(latent, cand_feats, cand_masks)
            k_decisions = torch.argmax(k_dist.logits, dim=-1) if deterministic else k_dist.sample()
            k_log_probs = k_dist.log_prob(k_decisions)
        else:
            k_decisions = torch.clamp(avail, max=self.fixed_k)
            k_log_probs = torch.zeros(B, dtype=torch.float32, device=device)

        pair_logits = self.compute_pair_logits(latent, cand_feats, cand_masks)
        recipient_slots = torch.full((B, self.max_recipients), -1, dtype=torch.int64, device=device)
        recipient_log_probs = torch.zeros(B, dtype=torch.float32, device=device)

        curr_mask = cand_masks.clone()
        for step_m in range(self.max_recipients):
            need_more = (k_decisions > step_m) & (curr_mask.sum(dim=-1) > 0.5)
            if not need_more.any():
                break
            step_logits = pair_logits.masked_fill(curr_mask < 0.5, -1e9)
            # Safe fallback row for inactive rows so Categorical never gets all -1e9
            no_valid = curr_mask.sum(dim=-1) < 0.5
            if no_valid.any():
                step_logits = step_logits.clone()
                step_logits[no_valid, 0] = 0.0

            dist = Categorical(logits=step_logits)
            chosen = torch.argmax(step_logits, dim=-1) if deterministic else dist.sample()
            lp = dist.log_prob(chosen)

            recipient_slots[:, step_m] = torch.where(need_more, chosen, recipient_slots[:, step_m])
            if not self.broadcast_mode:
                recipient_log_probs = recipient_log_probs + torch.where(
                    need_more, lp, torch.zeros_like(lp)
                )

            # Remove chosen candidate without replacement (vectorized scatter)
            row_upd = torch.ones_like(curr_mask)
            row_upd.scatter_(1, chosen.unsqueeze(1), (~need_more).float().unsqueeze(1))
            curr_mask = curr_mask * row_upd

        return k_decisions, k_log_probs, recipient_slots, recipient_log_probs

    def evaluate_routing(
        self,
        latent: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_masks: torch.Tensor,
        k_decisions: torch.Tensor,
        recipient_slots: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Re-evaluates stored K and ordered recipient selections for PPO update.
        Returns (k_log_probs, k_entropy, recipient_log_probs, recipient_entropy).
        """
        B = latent.shape[0]
        device = latent.device

        if self.use_adaptive_topk and not self.broadcast_mode:
            k_dist = self.compute_count_dist(latent, cand_feats, cand_masks)
            k_lp = k_dist.log_prob(k_decisions)
            k_ent = k_dist.entropy()
        else:
            k_lp = torch.zeros(B, dtype=torch.float32, device=device)
            k_ent = torch.zeros(B, dtype=torch.float32, device=device)

        if self.broadcast_mode:
            zeros = torch.zeros(B, dtype=torch.float32, device=device)
            return k_lp, k_ent, zeros, zeros

        pair_logits = self.compute_pair_logits(latent, cand_feats, cand_masks)
        curr_mask = cand_masks.clone()
        rec_lp = torch.zeros(B, dtype=torch.float32, device=device)
        rec_ent = torch.zeros(B, dtype=torch.float32, device=device)

        for step_m in range(self.max_recipients):
            slot_m = recipient_slots[:, step_m]
            active_m = (slot_m >= 0) & (curr_mask.sum(dim=-1) > 0.5)
            if not active_m.any():
                break

            step_logits = pair_logits.masked_fill(curr_mask < 0.5, -1e9).clone()
            no_valid = curr_mask.sum(dim=-1) < 0.5
            if no_valid.any():
                step_logits[no_valid, 0] = 0.0

            safe_slot = torch.clamp(slot_m, min=0)
            dist = Categorical(logits=step_logits)
            lp = dist.log_prob(safe_slot)
            ent = dist.entropy()

            rec_lp = rec_lp + torch.where(active_m, lp, torch.zeros_like(lp))
            rec_ent = rec_ent + torch.where(active_m, ent, torch.zeros_like(ent))

            row_upd = torch.ones_like(curr_mask)
            row_upd.scatter_(1, safe_slot.unsqueeze(1), (~active_m).float().unsqueeze(1))
            curr_mask = curr_mask * row_upd

        return k_lp, k_ent, rec_lp, rec_ent
