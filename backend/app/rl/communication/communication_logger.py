"""
Communication Logger and Telemetry Accounting.
Tracks messages attempted, transmitted, delivered, bytes, frequency, and reduction percentages.
Provides serialization for live WebSocket streaming and experiment reporting.
"""

from typing import Dict, List, Any, Optional
from collections import deque
import numpy as np


class CommunicationLogger:
    """
    Tracks and aggregates multi-agent communication telemetry.
    Computes communication reduction percentages against continuous broadcast baselines.
    """

    def __init__(self, num_agents: int, event_buffer_size: int = 100):
        self.num_agents = num_agents
        self.event_buffer_size = event_buffer_size

        self.messages_attempted: int = 0
        self.messages_transmitted: int = 0
        self.messages_delivered: int = 0
        self.total_bytes: int = 0
        self.total_agent_steps: int = 0
        self.dropped_messages: int = 0

        self.recent_events: deque = deque(maxlen=event_buffer_size)

    def reset_episode(self) -> None:
        """Resets counters at the start of an evaluation or training episode."""
        self.messages_attempted = 0
        self.messages_transmitted = 0
        self.messages_delivered = 0
        self.total_bytes = 0
        self.total_agent_steps = 0
        self.dropped_messages = 0
        self.recent_events.clear()

    def log_step(
        self,
        step: int,
        gate_decisions: Dict[str, bool],
        routing_events: List[Dict[str, Any]],
        bytes_per_msg: int
    ) -> None:
        """Logs communication events for one environment step."""
        self.total_agent_steps += self.num_agents
        self.messages_attempted += len(gate_decisions)

        step_transmitted = sum(1 for sent in gate_decisions.values() if sent)
        self.messages_transmitted += step_transmitted

        for event in routing_events:
            sender = event.get("sender")
            receiver = event.get("receiver")
            delivered = event.get("delivered", False)
            dropped = event.get("drop", False)

            if dropped:
                self.dropped_messages += 1
            elif delivered:
                self.messages_delivered += 1
                self.total_bytes += bytes_per_msg

            self.recent_events.append({
                "step": step,
                "sender": f"agent_{sender}" if isinstance(sender, int) else str(sender),
                "receiver": f"agent_{receiver}" if isinstance(receiver, int) else str(receiver),
                "weight": float(event.get("weight", 1.0)),
                "delivered": delivered,
                "dropped": dropped,
                "bytes": bytes_per_msg if delivered else 0
            })

    @property
    def communication_frequency(self) -> float:
        """Proportion of agent-steps in which a message transmission was triggered."""
        if self.total_agent_steps == 0:
            return 0.0
        return float(self.messages_transmitted / self.total_agent_steps)

    @property
    def packet_delivery_ratio(self) -> float:
        """Ratio of successfully delivered messages to total routed messages."""
        total = self.messages_delivered + self.dropped_messages
        if total == 0:
            return 1.0
        return float(self.messages_delivered / total)

    def compute_communication_reduction(self, baseline_deliveries: int) -> float:
        """
        Computes communication reduction percentage relative to continuous broadcast baseline:
            Reduction (%) = 100 * (1 - (proposed_deliveries / baseline_deliveries))
        """
        if baseline_deliveries <= 0:
            return 0.0
        reduction = 100.0 * (1.0 - (self.messages_delivered / baseline_deliveries))
        return float(max(0.0, min(100.0, reduction)))

    def get_summary(self, baseline_deliveries: Optional[int] = None) -> Dict[str, Any]:
        """Returns structured communication metrics summary for dashboard analytics."""
        reduction_pct = 0.0
        if baseline_deliveries is not None and baseline_deliveries > 0:
            reduction_pct = self.compute_communication_reduction(baseline_deliveries)

        return {
            "messages_attempted": self.messages_attempted,
            "messages_transmitted": self.messages_transmitted,
            "messages_delivered": self.messages_delivered,
            "total_bytes": self.total_bytes,
            "dropped_messages": self.dropped_messages,
            "total_agent_steps": self.total_agent_steps,
            "communication_frequency": round(self.communication_frequency, 4),
            "packet_delivery_ratio": round(self.packet_delivery_ratio, 4),
            "communication_reduction_pct": round(reduction_pct, 2),
            "recent_events": list(self.recent_events)[-20:],  # Return top 20 latest events
        }
