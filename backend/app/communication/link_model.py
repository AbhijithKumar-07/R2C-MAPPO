"""
Directed Communication Link Model.
Models per-directed-link (sender -> receiver) independent Bernoulli packet drops,
correlated two-state Gilbert-Elliott burst outages, range/occlusion limits,
and strictly causal ACK-based reliability estimation (no future/hidden leakage).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.app.envs.geometry import RackBlock


@dataclass
class ChannelConfig:
    """Configuration for the stochastic inter-agent communication channel simulator."""
    channel_mode: str = "ideal"  # "ideal", "bernoulli", "gilbert_elliott", "combined"
    packet_drop_prob: float = 0.0
    ge_p_good_to_bad: float = 0.05
    ge_p_bad_to_good: float = 0.30
    ge_drop_good: float = 0.02
    ge_drop_bad: float = 0.65
    delay_ms_choices: Tuple[float, ...] = (0.0,)
    delay_jitter_ms: float = 0.0
    step_duration_ms: float = 50.0
    comm_range: float = 10.0  # Unlimited by default; finite e.g. 0.9 for range tests
    occlusion_drop_per_rack: float = 0.0
    bandwidth_bytes_per_step: int = 0  # 0 = unlimited
    queue_capacity_packets: int = 32
    message_ttl_steps: int = 10
    seed: int = 42


@dataclass
class DirectedLinkState:
    """State of a single directed wireless abstraction link i -> j."""
    sender: str
    receiver: str
    is_bad: bool = False
    ewma_reliability: float = 1.0
    last_ack_step: int = -1
    attempts_observed: int = 0
    deliveries_observed: int = 0


class DirectedLinkModel:
    """
    Maintains directed per-pair link Markov states and causal ACK reliability estimates.
    Note: This is a synthetic discrete-time channel abstraction, not a physical RF propagation model.
    """

    def __init__(self, config: ChannelConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.links: Dict[Tuple[str, str], DirectedLinkState] = {}

    def reset(self, agent_ids: List[str], seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.links.clear()
        for s in agent_ids:
            for r in agent_ids:
                if s != r:
                    self.links[(s, r)] = DirectedLinkState(sender=s, receiver=r)

    def ensure_link(self, sender: str, receiver: str) -> DirectedLinkState:
        key = (sender, receiver)
        if key not in self.links:
            self.links[key] = DirectedLinkState(sender=sender, receiver=receiver)
        return self.links[key]

    def step_markov_states(self) -> None:
        """Advances Gilbert-Elliott two-state Markov chains for all directed links."""
        if self.config.channel_mode not in ("gilbert_elliott", "combined"):
            return
        p_gb = self.config.ge_p_good_to_bad
        p_bg = self.config.ge_p_bad_to_good
        for link in self.links.values():
            u = float(self.rng.random())
            if link.is_bad:
                if u < p_bg:
                    link.is_bad = False
            else:
                if u < p_gb:
                    link.is_bad = True

    def check_range_and_sample_drop(
        self,
        sender: str,
        receiver: str,
        sender_pos: Optional[np.ndarray] = None,
        receiver_pos: Optional[np.ndarray] = None,
        racks: Optional[List[RackBlock]] = None,
    ) -> Tuple[bool, bool]:
        """
        Evaluates reachability and exogenous channel drop for a single packet attempt.
        Returns (in_range, dropped_by_channel).
        """
        link = self.ensure_link(sender, receiver)

        if sender_pos is not None and receiver_pos is not None:
            dist = float(np.linalg.norm(sender_pos - receiver_pos))
            if dist > self.config.comm_range:
                return False, False

        mode = self.config.channel_mode
        if mode == "ideal" and self.config.packet_drop_prob <= 0.0 and self.config.occlusion_drop_per_rack <= 0.0:
            return True, False

        drop_p = 0.0
        if mode in ("bernoulli", "combined") or (mode == "ideal" and self.config.packet_drop_prob > 0.0):
            drop_p = max(drop_p, self.config.packet_drop_prob)

        if mode in ("gilbert_elliott", "combined"):
            ge_p = self.config.ge_drop_bad if link.is_bad else self.config.ge_drop_good
            drop_p = 1.0 - (1.0 - drop_p) * (1.0 - ge_p)

        if (
            self.config.occlusion_drop_per_rack > 0.0
            and sender_pos is not None
            and receiver_pos is not None
            and racks
        ):
            n_occ = sum(1 for rk in racks if rk.segment_intersects(sender_pos, receiver_pos))
            if n_occ > 0:
                occ_p = min(0.9, n_occ * self.config.occlusion_drop_per_rack)
                drop_p = 1.0 - (1.0 - drop_p) * (1.0 - occ_p)

        dropped = float(self.rng.random()) < float(np.clip(drop_p, 0.0, 1.0))
        return True, dropped

    def sample_delay_ms(self) -> float:
        """Samples non-negative transmission latency in milliseconds."""
        choices = self.config.delay_ms_choices or (0.0,)
        base = float(choices[int(self.rng.integers(0, len(choices)))])
        if self.config.delay_jitter_ms > 0.0:
            jitter = float(self.rng.exponential(self.config.delay_jitter_ms))
            base += jitter
        return max(0.0, base)

    def record_causal_feedback(self, sender: str, receiver: str, delivered: bool, current_step: int, alpha: float = 0.2) -> None:
        """
        Updates locally observable ACK reliability estimate ONLY after an outcome is observed.
        Never leaks hidden Markov state or future drops.
        """
        link = self.ensure_link(sender, receiver)
        link.attempts_observed += 1
        if delivered:
            link.deliveries_observed += 1
            link.last_ack_step = current_step
        obs_val = 1.0 if delivered else 0.0
        link.ewma_reliability = (1.0 - alpha) * link.ewma_reliability + alpha * obs_val

    def get_observable_link_features(self, sender: str, receiver: str, current_step: int) -> Tuple[float, float]:
        """Returns decentralized observable link features: (ewma_reliability, recency_norm)."""
        link = self.ensure_link(sender, receiver)
        if link.last_ack_step < 0:
            recency = 1.0
        else:
            recency = float(np.clip((current_step - link.last_ack_step) / 20.0, 0.0, 1.0))
        return float(link.ewma_reliability), recency
