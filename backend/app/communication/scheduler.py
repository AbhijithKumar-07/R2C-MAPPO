"""
Packet Representation & Delay/Bandwidth Queue Scheduler.
Manages per-step byte budgets, finite queue capacity, delivery timestamps,
sequence numbers, expiration, and out-of-order tracking.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class Packet:
    """Directed inter-agent communication packet with full lifecycle metadata."""
    seq_num: int
    sender: str
    receiver: str
    payload: np.ndarray
    payload_bytes: int
    gen_step: int
    gen_time_ms: float
    delivery_step: int
    delivery_time_ms: float
    state_summary: Optional[np.ndarray] = None  # Optional [px, py, vx, vy] encoded in msg
    attention_weight: float = 1.0
    status: str = "ATTEMPTED"  # ATTEMPTED, QUEUED, DELIVERED, DROPPED_CHANNEL, DROPPED_QUEUE, EXPIRED, OUT_OF_ORDER, RANGE_UNREACHABLE


class DeliveryQueueScheduler:
    """
    Finite-capacity FIFO/priority delivery queue enforcing byte bandwidth limits,
    scheduled arrival steps, TTL expiration, and out-of-order detection.
    """

    def __init__(
        self,
        queue_capacity_packets: int = 32,
        bandwidth_bytes_per_step: int = 0,
        message_ttl_steps: int = 10,
        step_duration_ms: float = 50.0,
    ):
        self.queue_capacity_packets = max(int(queue_capacity_packets), 1)
        self.bandwidth_bytes_per_step = max(int(bandwidth_bytes_per_step), 0)
        self.message_ttl_steps = max(int(message_ttl_steps), 1)
        self.step_duration_ms = float(step_duration_ms)

        self.queue: Deque[Packet] = deque()
        self.seq_counters: Dict[Tuple[str, str], int] = {}
        self.max_delivered_seq: Dict[Tuple[str, str], int] = {}
        self.last_bw_deferred_count: int = 0

    def reset(self) -> None:
        self.queue.clear()
        self.seq_counters.clear()
        self.max_delivered_seq.clear()
        self.last_bw_deferred_count = 0

    def next_seq(self, sender: str, receiver: str) -> int:
        key = (sender, receiver)
        nxt = self.seq_counters.get(key, 0) + 1
        self.seq_counters[key] = nxt
        return nxt

    def enqueue(self, packet: Packet) -> bool:
        """Enqueues packet if queue has space. Returns False on queue overflow."""
        if len(self.queue) >= self.queue_capacity_packets:
            packet.status = "DROPPED_QUEUE"
            return False
        packet.status = "QUEUED"
        self.queue.append(packet)
        return True

    def pop_due_packets(self, current_step: int) -> Tuple[List[Packet], List[Packet], List[Packet]]:
        """
        Releases packets scheduled for arrival at or before `current_step` within
        per-step bandwidth budget.
        Returns (delivered_packets, expired_packets, out_of_order_packets).
        """
        delivered: List[Packet] = []
        expired: List[Packet] = []
        out_of_order: List[Packet] = []
        remaining: Deque[Packet] = deque()

        bytes_used_this_step = 0
        bw_cap = self.bandwidth_bytes_per_step
        self.last_bw_deferred_count = 0

        # Process in arrival-step order to respect causality
        sorted_items = sorted(self.queue, key=lambda p: (p.delivery_step, p.gen_step, p.seq_num))

        for pkt in sorted_items:
            age_steps = current_step - pkt.gen_step
            if age_steps > self.message_ttl_steps:
                pkt.status = "EXPIRED"
                expired.append(pkt)
                continue

            if pkt.delivery_step <= current_step:
                if bw_cap > 0 and (bytes_used_this_step + pkt.payload_bytes) > bw_cap:
                    # Wait in queue for next step bandwidth window
                    self.last_bw_deferred_count += 1
                    remaining.append(pkt)
                    continue

                bytes_used_this_step += pkt.payload_bytes
                pkt.delivery_step = current_step
                pkt.delivery_time_ms = float(current_step) * self.step_duration_ms

                key = (pkt.sender, pkt.receiver)
                prev_max = self.max_delivered_seq.get(key, 0)
                if pkt.seq_num < prev_max:
                    pkt.status = "OUT_OF_ORDER"
                    out_of_order.append(pkt)
                else:
                    self.max_delivered_seq[key] = pkt.seq_num
                    pkt.status = "DELIVERED"
                delivered.append(pkt)
            else:
                remaining.append(pkt)

        self.queue = remaining
        return delivered, expired, out_of_order
