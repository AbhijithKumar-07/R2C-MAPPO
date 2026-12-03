"""
Stochastic Communication Channel Simulator.
Orchestrates the end-to-end directed packet pipeline:
policy attempt -> range/link check -> loss sampling -> queue/bandwidth admission ->
delayed delivery -> expiry/sequence check -> receiver observation & causal ACK feedback.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.app.communication.link_model import ChannelConfig, DirectedLinkModel
from backend.app.communication.metrics import ChannelMetrics
from backend.app.communication.scheduler import DeliveryQueueScheduler, Packet
from backend.app.envs.geometry import RackBlock


class StochasticChannelSimulator:
    """
    Configurable directed multi-agent communication channel simulator.
    Tracks distinct packet fates (attempted, queued, delivered, channel drop, queue drop,
    range drop, expired, out-of-order) without leaking future channel draws to policies.
    """

    def __init__(self, config: Optional[ChannelConfig] = None):
        self.config = config or ChannelConfig()
        self.link_model = DirectedLinkModel(self.config)
        self.scheduler = DeliveryQueueScheduler(
            queue_capacity_packets=self.config.queue_capacity_packets,
            bandwidth_bytes_per_step=self.config.bandwidth_bytes_per_step,
            message_ttl_steps=self.config.message_ttl_steps,
            step_duration_ms=self.config.step_duration_ms,
        )
        self.metrics = ChannelMetrics()
        self.recent_events: List[Dict[str, Any]] = []

    def reset(self, agent_ids: List[str], seed: Optional[int] = None) -> None:
        self.link_model.reset(agent_ids, seed=seed)
        self.scheduler.reset()
        self.metrics.reset()
        self.recent_events.clear()

    def step(
        self,
        current_step: int,
        transmissions: List[Dict[str, Any]],
        agent_positions: Optional[Dict[str, np.ndarray]] = None,
        racks: Optional[List[RackBlock]] = None,
    ) -> Tuple[Dict[str, List[Packet]], List[Packet]]:
        """
        Simulates one step of the communication channel:
        1. Advance Gilbert-Elliott link Markov states.
        2. Admit attempted transmissions into link + delay queue.
        3. Pop due deliveries (and expirations), update causal ACK estimates, record metrics.

        Each item in `transmissions` expects:
            {
                "sender": str,
                "receiver": str,
                "payload": np.ndarray,
                "bytes": int,
                "state_summary": Optional[np.ndarray],  # [px, py, vx, vy]
                "weight": float,
            }
        Returns:
            delivered_by_receiver: Dict[receiver_id, List[Packet]]
            step_events: List[Packet] for logging/visualization
        """
        self.link_model.step_markov_states()
        step_events: List[Packet] = []
        agent_positions = agent_positions or {}

        for tx in transmissions:
            sender = str(tx["sender"])
            receiver = str(tx["receiver"])
            if sender == receiver:
                continue

            payload = np.asarray(tx["payload"], dtype=np.float32)
            payload_bytes = int(tx.get("bytes", payload.size * 4 + 16))
            state_summary = tx.get("state_summary")
            if state_summary is not None:
                state_summary = np.asarray(state_summary, dtype=np.float32)

            seq = self.scheduler.next_seq(sender, receiver)
            delay_ms = self.link_model.sample_delay_ms()
            delay_steps = int(np.round(delay_ms / max(self.config.step_duration_ms, 1e-6)))
            gen_time_ms = float(current_step) * self.config.step_duration_ms

            pkt = Packet(
                seq_num=seq,
                sender=sender,
                receiver=receiver,
                payload=payload,
                payload_bytes=payload_bytes,
                gen_step=current_step,
                gen_time_ms=gen_time_ms,
                delivery_step=current_step + delay_steps,
                delivery_time_ms=gen_time_ms + float(delay_steps) * self.config.step_duration_ms,
                state_summary=state_summary,
                attention_weight=float(tx.get("weight", 1.0)),
                status="ATTEMPTED",
            )

            self.metrics.attempted_messages += 1
            self.metrics.attempted_bytes += payload_bytes

            in_range, dropped_channel = self.link_model.check_range_and_sample_drop(
                sender=sender,
                receiver=receiver,
                sender_pos=agent_positions.get(sender),
                receiver_pos=agent_positions.get(receiver),
                racks=racks,
            )

            if not in_range:
                pkt.status = "RANGE_UNREACHABLE"
                self.metrics.dropped_range_messages += 1
                self.link_model.record_causal_feedback(sender, receiver, False, current_step)
                step_events.append(pkt)
                continue

            if dropped_channel:
                pkt.status = "DROPPED_CHANNEL"
                self.metrics.dropped_channel_messages += 1
                self.metrics.dropped_channel_bytes += payload_bytes
                self.link_model.record_causal_feedback(sender, receiver, False, current_step)
                step_events.append(pkt)
                continue

            if self.scheduler.enqueue(pkt):
                self.metrics.queued_messages += 1
            else:
                self.metrics.dropped_queue_messages += 1
                self.metrics.dropped_queue_bytes += payload_bytes
                self.link_model.record_causal_feedback(sender, receiver, False, current_step)
                step_events.append(pkt)

        # Release packets due at `current_step`
        delivered, expired, out_of_order = self.scheduler.pop_due_packets(current_step)
        self.metrics.in_queue_messages = len(self.scheduler.queue)
        self.metrics.bandwidth_deferred_events += self.scheduler.last_bw_deferred_count

        delivered_by_receiver: Dict[str, List[Packet]] = {}
        for pkt in delivered:
            self.metrics.delivered_messages += 1
            self.metrics.delivered_bytes += pkt.payload_bytes
            latency_ms = float(current_step - pkt.gen_step) * self.config.step_duration_ms
            self.metrics.latencies_ms.append(latency_ms)
            self.link_model.record_causal_feedback(pkt.sender, pkt.receiver, True, current_step)
            delivered_by_receiver.setdefault(pkt.receiver, []).append(pkt)
            step_events.append(pkt)

        for pkt in out_of_order:
            self.metrics.out_of_order_messages += 1

        for pkt in expired:
            self.metrics.expired_messages += 1
            self.metrics.expired_bytes += pkt.payload_bytes
            self.link_model.record_causal_feedback(pkt.sender, pkt.receiver, False, current_step)
            step_events.append(pkt)

        self.recent_events = [
            {
                "step": current_step,
                "seq": p.seq_num,
                "sender": p.sender,
                "receiver": p.receiver,
                "status": p.status,
                "bytes": p.payload_bytes,
                "gen_step": p.gen_step,
                "delivery_step": p.delivery_step,
                "latency_ms": float(max(0, current_step - p.gen_step)) * self.config.step_duration_ms,
                "weight": p.attention_weight,
            }
            for p in step_events
        ]

        return delivered_by_receiver, step_events
