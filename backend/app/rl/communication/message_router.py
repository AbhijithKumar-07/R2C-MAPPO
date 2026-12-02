"""
Selective Message Router.
Implements targeted inter-agent communication using key-query attention.
Directs messages to Top-k relevant recipients rather than indiscriminate broadcasting.
Includes channel perturbation (packet loss and network latency).
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.app.rl.common.networks import init_weights


class SelectiveMessageRouter(nn.Module):
    """
    Routes messages selectively among agents based on learned sender-key and receiver-query attention.
    Aggregates received messages into recipient context vectors c_j.
    """

    def __init__(
        self,
        message_dim: int = 8,
        feature_dim: int = 64,
        key_dim: int = 16,
        top_k: int = 1,
        relevance_threshold: float = 0.2,
        broadcast_mode: bool = False,
        packet_drop_rate: float = 0.0
    ):
        super().__init__()
        self.message_dim = message_dim
        self.feature_dim = feature_dim
        self.key_dim = key_dim
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.broadcast_mode = broadcast_mode
        self.packet_drop_rate = packet_drop_rate

        # Sender key and receiver query projections
        self.key_proj = nn.Linear(message_dim, key_dim)
        self.query_proj = nn.Linear(feature_dim, key_dim)

        self.apply(init_weights)

    def forward(
        self,
        messages: torch.Tensor,
        features: torch.Tensor,
        gate_decisions: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """
        Computes targeted message routing and aggregations.
        Args:
            messages: (num_agents, message_dim)
            features: (num_agents, feature_dim)
            gate_decisions: (num_agents, 1) float tensor {0.0, 1.0}
        Returns:
            aggregated_messages: (num_agents, message_dim) for receiver policies
            routing_events: List of metadata dicts describing each delivery
        """
        num_agents = messages.shape[0]
        device = messages.device

        # If only 1 agent or no messages sent, return zeros
        if num_agents <= 1 or gate_decisions.sum() == 0.0:
            return torch.zeros_like(messages), []

        keys = self.key_proj(messages)  # (N, key_dim)
        queries = self.query_proj(features)  # (N, key_dim)

        # Scaled dot-product attention matrix: (N_senders, N_receivers)
        scores = torch.matmul(keys, queries.transpose(0, 1)) / np.sqrt(self.key_dim)

        # Mask self-communication (agents do not send to themselves)
        diag_mask = torch.eye(num_agents, device=device, dtype=torch.bool)
        scores = scores.masked_fill(diag_mask, -1e9)

        attention_weights = F.softmax(scores, dim=-1)  # (N, N)

        aggregated_messages = torch.zeros_like(messages)
        routing_events: List[Dict[str, Any]] = []

        for sender_idx in range(num_agents):
            if gate_decisions[sender_idx].item() < 0.5:
                continue  # Agent chose to remain silent

            # Candidate recipients (all other agents)
            recipient_weights = attention_weights[sender_idx].clone()
            recipient_weights[sender_idx] = 0.0

            if self.broadcast_mode:
                # Deliver to all other agents
                chosen_recipients = [j for j in range(num_agents) if j != sender_idx]
            else:
                # Top-k selection above relevance threshold
                k = min(self.top_k, num_agents - 1)
                top_vals, top_indices = torch.topk(recipient_weights, k)
                chosen_recipients = [
                    int(idx.item())
                    for idx, val in zip(top_indices, top_vals)
                    if val.item() >= self.relevance_threshold
                ]

            for rec_idx in chosen_recipients:
                # Channel packet drop simulation
                if self.packet_drop_rate > 0.0 and np.random.random() < self.packet_drop_rate:
                    routing_events.append({
                        "sender": sender_idx,
                        "receiver": rec_idx,
                        "weight": float(attention_weights[sender_idx, rec_idx].item()),
                        "delivered": False,
                        "drop": True
                    })
                    continue

                weight = attention_weights[sender_idx, rec_idx]
                aggregated_messages[rec_idx] += weight * messages[sender_idx]
                routing_events.append({
                    "sender": sender_idx,
                    "receiver": rec_idx,
                    "weight": float(weight.item()),
                    "delivered": True,
                    "drop": False
                })

        return aggregated_messages, routing_events
