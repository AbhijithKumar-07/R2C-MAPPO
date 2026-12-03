"""
Communication Channel & AoI Metrics Ledger.
Strictly separates attempted sender transmissions from channel drops, queue overflows,
TTL expirations, out-of-order deliveries, latency, and Age of Information (AoI).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class ChannelMetrics:
    """Comprehensive packet-level accounting for evaluation and training diagnostics."""
    attempted_messages: int = 0
    attempted_bytes: int = 0
    queued_messages: int = 0
    in_queue_messages: int = 0
    bandwidth_deferred_events: int = 0
    delivered_messages: int = 0
    delivered_bytes: int = 0
    dropped_channel_messages: int = 0
    dropped_channel_bytes: int = 0
    dropped_queue_messages: int = 0
    dropped_queue_bytes: int = 0
    dropped_range_messages: int = 0
    expired_messages: int = 0
    expired_bytes: int = 0
    out_of_order_messages: int = 0
    latencies_ms: List[float] = field(default_factory=list)
    aoi_samples_ms: List[float] = field(default_factory=list)
    stale_uses: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    prediction_errors: List[float] = field(default_factory=list)

    def reset(self) -> None:
        self.attempted_messages = 0
        self.attempted_bytes = 0
        self.queued_messages = 0
        self.in_queue_messages = 0
        self.bandwidth_deferred_events = 0
        self.delivered_messages = 0
        self.delivered_bytes = 0
        self.dropped_channel_messages = 0
        self.dropped_channel_bytes = 0
        self.dropped_queue_messages = 0
        self.dropped_queue_bytes = 0
        self.dropped_range_messages = 0
        self.expired_messages = 0
        self.expired_bytes = 0
        self.out_of_order_messages = 0
        self.latencies_ms.clear()
        self.aoi_samples_ms.clear()
        self.stale_uses = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.prediction_errors.clear()

    @property
    def packet_delivery_ratio(self) -> Optional[float]:
        """Returns delivered/attempted when attempted > 0, else None (undefined under silence)."""
        if self.attempted_messages == 0:
            return None
        return float(self.delivered_messages / self.attempted_messages)

    @property
    def channel_loss_rate(self) -> Optional[float]:
        if self.attempted_messages == 0:
            return None
        return float(self.dropped_channel_messages / self.attempted_messages)

    @property
    def queue_drop_rate(self) -> Optional[float]:
        if self.attempted_messages == 0:
            return None
        return float(self.dropped_queue_messages / self.attempted_messages)

    @property
    def expiry_rate(self) -> Optional[float]:
        if self.attempted_messages == 0:
            return None
        return float(self.expired_messages / self.attempted_messages)

    @property
    def mean_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return float(np.mean(self.latencies_ms))

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return float(np.percentile(self.latencies_ms, 95))

    @property
    def mean_aoi_ms(self) -> float:
        if not self.aoi_samples_ms:
            return 0.0
        return float(np.mean(self.aoi_samples_ms))

    @property
    def p95_aoi_ms(self) -> float:
        if not self.aoi_samples_ms:
            return 0.0
        return float(np.percentile(self.aoi_samples_ms, 95))

    @property
    def mean_prediction_error(self) -> float:
        if not self.prediction_errors:
            return 0.0
        return float(np.mean(self.prediction_errors))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempted_messages": self.attempted_messages,
            "attempted_bytes": self.attempted_bytes,
            "queued_messages": self.queued_messages,
            "in_queue_messages": self.in_queue_messages,
            "bandwidth_deferred_events": self.bandwidth_deferred_events,
            "delivered_messages": self.delivered_messages,
            "delivered_bytes": self.delivered_bytes,
            "dropped_channel_messages": self.dropped_channel_messages,
            "dropped_queue_messages": self.dropped_queue_messages,
            "dropped_range_messages": self.dropped_range_messages,
            "expired_messages": self.expired_messages,
            "out_of_order_messages": self.out_of_order_messages,
            "packet_delivery_ratio": self.packet_delivery_ratio,
            "pdr_defined": self.attempted_messages > 0,
            "channel_loss_rate": self.channel_loss_rate,
            "queue_drop_rate": self.queue_drop_rate,
            "expiry_rate": self.expiry_rate,
            "mean_latency_ms": self.mean_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "mean_aoi_ms": self.mean_aoi_ms,
            "p95_aoi_ms": self.p95_aoi_ms,
            "stale_uses": self.stale_uses,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "mean_prediction_error": self.mean_prediction_error,
        }
