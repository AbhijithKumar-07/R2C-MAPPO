"""
Age of Information (AoI) Message Cache and Constant-Velocity Stale-State Estimator.
Maintains one freshest accepted packet per sender at each receiver, computes AoI from
source generation timestamps (Delta_ij(t) = t - u_ij), tracks cache validity/expiration,
and predicts stale neighbor position/velocity with propagated uncertainty Sigma_ij(t).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.app.communication.metrics import ChannelMetrics
from backend.app.communication.scheduler import Packet


@dataclass
class CachedNeighborEntry:
    sender_id: str
    payload: np.ndarray
    state_summary: np.ndarray  # [px, py, vx, vy] at gen_step
    gen_step: int
    gen_time_ms: float
    recv_step: int
    recv_time_ms: float
    seq_num: int
    valid: bool = True


@dataclass
class StaleStateEstimate:
    """Output of querying cached neighbor knowledge at step t."""
    sender_id: str
    has_data: bool
    is_fresh: bool  # True if delivered this step (AoI == 0 or fresh arrival)
    is_stale_reuse: bool
    is_expired: bool
    payload: np.ndarray
    aoi_steps: float
    aoi_ms: float
    predicted_pos: np.ndarray
    predicted_vel: np.ndarray
    uncertainty: float  # Scalar trace/std proxy Sigma_ij(t)


class AoIMessageCache:
    """
    Receiver-side AoI-aware message manager and constant-velocity stale-state predictor.
    Supports ablation flags: `use_cache`, `use_aoi`, `use_stale_prediction`.
    """

    def __init__(
        self,
        message_dim: int = 8,
        cache_max_age_steps: int = 10,
        step_duration_ms: float = 50.0,
        use_cache: bool = True,
        use_aoi: bool = True,
        use_stale_prediction: bool = True,
        sigma_0: float = 0.01,
        process_noise_q: float = 0.008,
        cache_decay_alpha: float = 0.25,
        unnorm_freshness_gate: bool = False,
    ):
        self.message_dim = message_dim
        self.cache_max_age_steps = max(int(cache_max_age_steps), 0)
        self.step_duration_ms = float(step_duration_ms)
        self.use_cache = use_cache
        self.use_aoi = use_aoi
        self.use_stale_prediction = use_stale_prediction
        self.sigma_0 = float(sigma_0)
        self.process_noise_q = float(process_noise_q)
        self.cache_decay_alpha = float(cache_decay_alpha)
        self.unnorm_freshness_gate = bool(unnorm_freshness_gate)

        # cache[receiver_id][sender_id] -> CachedNeighborEntry
        self.cache: Dict[str, Dict[str, CachedNeighborEntry]] = {}
        self.fresh_this_step: Dict[str, set[str]] = {}

    def invalidate_all(self) -> None:
        """Clears cached entries (e.g. after latent encoder parameter updates)."""
        for aid in list(self.cache.keys()):
            self.cache[aid].clear()
            self.fresh_this_step[aid] = set()

    def reset(self, agent_ids: List[str]) -> None:
        self.cache = {aid: {} for aid in agent_ids}
        self.fresh_this_step = {aid: set() for aid in agent_ids}

    def update(
        self,
        receiver_id: str,
        delivered_packets: List[Packet],
        current_step: int,
    ) -> None:
        """Updates receiver cache with actually delivered packets."""
        if receiver_id not in self.cache:
            self.cache[receiver_id] = {}
        self.fresh_this_step[receiver_id] = set()

        recv_cache = self.cache[receiver_id]
        for pkt in delivered_packets:
            age_steps = current_step - pkt.gen_step
            if age_steps > self.cache_max_age_steps:
                continue

            existing = recv_cache.get(pkt.sender)
            # Only accept if strictly fresher generation or sequence number
            if existing is not None and pkt.gen_step < existing.gen_step:
                continue
            if existing is not None and pkt.gen_step == existing.gen_step and pkt.seq_num <= existing.seq_num:
                continue

            state_sum = (
                pkt.state_summary.copy()
                if pkt.state_summary is not None
                else np.zeros(4, dtype=np.float32)
            )
            recv_cache[pkt.sender] = CachedNeighborEntry(
                sender_id=pkt.sender,
                payload=pkt.payload.copy(),
                state_summary=state_sum,
                gen_step=pkt.gen_step,
                gen_time_ms=pkt.gen_time_ms,
                recv_step=current_step,
                recv_time_ms=float(current_step) * self.step_duration_ms,
                seq_num=pkt.seq_num,
                valid=True,
            )
            self.fresh_this_step[receiver_id].add(pkt.sender)

    def get_neighbor_estimate(
        self,
        receiver_id: str,
        sender_id: str,
        current_step: int,
        metrics: Optional[ChannelMetrics] = None,
    ) -> StaleStateEstimate:
        """
        Retrieves freshest valid entry for `sender_id` at `receiver_id`, computes source-based AoI,
        checks cache expiration, and applies constant-velocity prediction + uncertainty growth.
        """
        recv_cache = self.cache.get(receiver_id, {})
        entry = recv_cache.get(sender_id)
        arrived_now = sender_id in self.fresh_this_step.get(receiver_id, set())

        if entry is None:
            if metrics is not None:
                metrics.cache_misses += 1
            return StaleStateEstimate(
                sender_id=sender_id,
                has_data=False,
                is_fresh=False,
                is_stale_reuse=False,
                is_expired=False,
                payload=np.zeros(self.message_dim, dtype=np.float32),
                aoi_steps=float(self.cache_max_age_steps + 1),
                aoi_ms=float(self.cache_max_age_steps + 1) * self.step_duration_ms,
                predicted_pos=np.zeros(2, dtype=np.float32),
                predicted_vel=np.zeros(2, dtype=np.float32),
                uncertainty=1.0,
            )

        aoi_steps = float(max(0, current_step - entry.gen_step))
        aoi_ms = aoi_steps * self.step_duration_ms

        # If cache reuse is disabled, only allow messages delivered in the current step
        if (not self.use_cache and not arrived_now) or (aoi_steps > self.cache_max_age_steps):
            entry.valid = False
            if metrics is not None:
                metrics.cache_misses += 1
            return StaleStateEstimate(
                sender_id=sender_id,
                has_data=False,
                is_fresh=False,
                is_stale_reuse=False,
                is_expired=aoi_steps > self.cache_max_age_steps,
                payload=np.zeros(self.message_dim, dtype=np.float32),
                aoi_steps=aoi_steps,
                aoi_ms=aoi_ms,
                predicted_pos=np.zeros(2, dtype=np.float32),
                predicted_vel=np.zeros(2, dtype=np.float32),
                uncertainty=1.0,
            )

        if metrics is not None:
            metrics.cache_hits += 1
            metrics.aoi_samples_ms.append(aoi_ms)
            if not arrived_now:
                metrics.stale_uses += 1

        p0 = entry.state_summary[:2]
        v0 = entry.state_summary[2:4]
        if self.use_stale_prediction and aoi_steps > 0.0:
            pred_pos = p0 + v0 * aoi_steps
        else:
            pred_pos = p0.copy()

        uncertainty = float(np.clip(self.sigma_0 + self.process_noise_q * aoi_steps, 0.0, 1.0))

        return StaleStateEstimate(
            sender_id=sender_id,
            has_data=True,
            is_fresh=arrived_now,
            is_stale_reuse=not arrived_now,
            is_expired=False,
            payload=entry.payload.copy(),
            aoi_steps=aoi_steps,
            aoi_ms=aoi_ms,
            predicted_pos=pred_pos.astype(np.float32),
            predicted_vel=v0.astype(np.float32),
            uncertainty=uncertainty,
        )

    def aggregate_for_receiver(
        self,
        receiver_id: str,
        peer_ids: List[str],
        current_step: int,
        metrics: Optional[ChannelMetrics] = None,
        ground_truth_positions: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """
        Aggregates all valid cached/fresh neighbor messages for `receiver_id`.
        Returns aggregated message vector, mean/min AoI, uncertainty, and per-peer details.
        `ground_truth_positions` is strictly for evaluation error logging (never exposed to actor).
        """
        estimates: Dict[str, StaleStateEstimate] = {}
        valid_payloads: List[np.ndarray] = []
        weights: List[float] = []
        peer_weights: Dict[str, float] = {}
        aois: List[float] = []
        uncertainties: List[float] = []

        for pid in peer_ids:
            if pid == receiver_id:
                continue
            est = self.get_neighbor_estimate(receiver_id, pid, current_step, metrics=metrics)
            estimates[pid] = est
            if est.has_data:
                if self.use_aoi:
                    # Freshness-attenuated weight (soft decay with AoI + uncertainty)
                    w = float(np.exp(-self.cache_decay_alpha * est.aoi_steps) * (1.0 - 0.5 * est.uncertainty))
                else:
                    w = 1.0
                w_clamped = max(w, 1e-3)
                valid_payloads.append(est.payload)
                weights.append(w_clamped)
                peer_weights[pid] = w_clamped
                aois.append(est.aoi_steps)
                uncertainties.append(est.uncertainty)

                if metrics is not None and ground_truth_positions and pid in ground_truth_positions:
                    err = float(np.linalg.norm(est.predicted_pos - ground_truth_positions[pid]))
                    metrics.prediction_errors.append(err)

        if valid_payloads:
            w_arr = np.asarray(weights, dtype=np.float32)
            w_norm = w_arr / (np.sum(w_arr) + 1e-8)
            fresh_gate = float(np.clip(np.sum(w_arr * w_norm), 0.0, 1.0)) if self.unnorm_freshness_gate else 1.0
            agg_msg = (np.sum(np.stack(valid_payloads, axis=0) * w_norm[:, None], axis=0) * fresh_gate).astype(np.float32)
            mean_aoi_steps = float(np.mean(aois))
            mean_uncertainty = float(np.mean(uncertainties))
            has_any = 1.0
        else:
            agg_msg = np.zeros(self.message_dim, dtype=np.float32)
            mean_aoi_steps = float(self.cache_max_age_steps)
            mean_uncertainty = 1.0
            fresh_gate = 0.0
            has_any = 0.0

        return {
            "aggregated_message": agg_msg,
            "mean_aoi_steps": mean_aoi_steps,
            "mean_aoi_norm": float(np.clip(mean_aoi_steps / max(self.cache_max_age_steps, 1), 0.0, 1.0)),
            "mean_uncertainty": mean_uncertainty,
            "has_valid_cache": has_any,
            "fresh_gate": fresh_gate,
            "peer_weights": peer_weights,
            "estimates": estimates,
        }
