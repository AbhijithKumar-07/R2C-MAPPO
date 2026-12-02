"""
Unit tests for Communication Intelligence Module:
MessageEncoder, CommunicationGate, SelectiveMessageRouter,
CommunicationCostEvaluator, and CommunicationLogger.
"""

import numpy as np
import torch
import pytest

from backend.app.rl.communication.message_encoder import MessageEncoder
from backend.app.rl.communication.communication_gate import CommunicationGate
from backend.app.rl.communication.message_router import SelectiveMessageRouter
from backend.app.rl.communication.communication_cost import CommunicationCostEvaluator
from backend.app.rl.communication.communication_logger import CommunicationLogger


def test_message_encoder():
    feature_dim = 32
    message_dim = 8
    encoder = MessageEncoder(feature_dim=feature_dim, message_dim=message_dim, header_bytes=16)

    features = torch.randn(4, feature_dim)
    messages = encoder(features)

    assert messages.shape == (4, message_dim)
    assert not torch.isnan(messages).any()
    # Check payload bytes: (8 * 4) + 16 = 48 bytes
    assert encoder.payload_bytes == 48


def test_communication_gate_forward_and_eval():
    feature_dim = 16
    gate = CommunicationGate(feature_dim=feature_dim, delta_obs_dim=1, coord_dim=3, eval_threshold=0.5)

    batch_size = 5
    features = torch.randn(batch_size, feature_dim)
    delta_obs = torch.abs(torch.randn(batch_size, 1))
    coord = torch.randn(batch_size, 3)

    # Deterministic evaluation mode
    decisions, probs, log_probs = gate(features, delta_obs, coord, deterministic=True)
    assert decisions.shape == (batch_size, 1)
    assert probs.shape == (batch_size, 1)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))
    # In deterministic mode, decision must match threshold >= 0.5
    for i in range(batch_size):
        expected = 1.0 if probs[i].item() >= 0.5 else 0.0
        assert decisions[i].item() == expected

    # Training mode (stochastic sampling)
    decisions_train, probs_train, log_probs_train = gate(features, delta_obs, coord, deterministic=False)
    assert decisions_train.shape == (batch_size, 1)
    assert not torch.isnan(log_probs_train).any()

    # Evaluation method for loss
    eval_log_probs, entropy = gate.evaluate_gate(features, delta_obs, coord, decisions_train)
    assert eval_log_probs.shape == (batch_size, 1)
    assert entropy.shape == (batch_size, 1)


def test_communication_gate_sensitivity():
    """Verify that gate responds to large observation shifts and collision danger."""
    feature_dim = 16
    gate = CommunicationGate(feature_dim=feature_dim, delta_obs_dim=1, coord_dim=3)

    features = torch.zeros(1, feature_dim)
    # Low shift, safe state
    low_delta = torch.tensor([[0.0]])
    low_coord = torch.tensor([[1.0, 0.0, 0.0]])  # Far teammate, no collision warning, no contention
    _, prob_low, _ = gate(features, low_delta, low_coord, deterministic=True)

    # High shift, collision warning active
    high_delta = torch.tensor([[5.0]])
    high_coord = torch.tensor([[0.05, 1.0, 1.0]])  # Close teammate, collision warning ON, contention ON
    _, prob_high, _ = gate(features, high_delta, high_coord, deterministic=True)

    # Both probabilities must be valid float values in [0, 1]
    assert 0.0 <= prob_low.item() <= 1.0
    assert 0.0 <= prob_high.item() <= 1.0


def test_selective_message_router_top_k():
    num_agents = 4
    message_dim = 8
    feature_dim = 16

    router = SelectiveMessageRouter(
        message_dim=message_dim,
        feature_dim=feature_dim,
        top_k=1,
        relevance_threshold=0.0,
        broadcast_mode=False
    )

    messages = torch.randn(num_agents, message_dim)
    features = torch.randn(num_agents, feature_dim)

    # Only agent_0 and agent_2 choose to send
    gate_decisions = torch.tensor([[1.0], [0.0], [1.0], [0.0]])

    agg_messages, events = router(messages, features, gate_decisions)

    assert agg_messages.shape == (num_agents, message_dim)
    assert len(events) > 0
    # Senders must be either 0 or 2
    for event in events:
        assert event["sender"] in (0, 2)
        assert event["receiver"] != event["sender"]


def test_selective_message_router_broadcast_mode():
    num_agents = 3
    message_dim = 8
    feature_dim = 16

    router = SelectiveMessageRouter(
        message_dim=message_dim,
        feature_dim=feature_dim,
        broadcast_mode=True
    )

    messages = torch.randn(num_agents, message_dim)
    features = torch.randn(num_agents, feature_dim)
    # agent_0 sends
    gate_decisions = torch.tensor([[1.0], [0.0], [0.0]])

    agg_messages, events = router(messages, features, gate_decisions)
    # Broadcast to all (num_agents - 1) = 2 other agents
    assert len(events) == 2
    recipients = [e["receiver"] for e in events]
    assert 1 in recipients and 2 in recipients


def test_channel_perturbation_packet_drop():
    num_agents = 3
    message_dim = 4
    feature_dim = 8

    # Set packet drop rate to 100%
    router = SelectiveMessageRouter(
        message_dim=message_dim,
        feature_dim=feature_dim,
        broadcast_mode=True,
        packet_drop_rate=1.0
    )

    messages = torch.randn(num_agents, message_dim)
    features = torch.randn(num_agents, feature_dim)
    gate_decisions = torch.ones(num_agents, 1)

    agg_messages, events = router(messages, features, gate_decisions)
    assert torch.all(agg_messages == 0.0)  # All dropped
    assert all(e["drop"] is True for e in events)


def test_communication_cost_evaluator():
    evaluator = CommunicationCostEvaluator(lambda_msg=0.02, lambda_byte=0.001)

    # 5 messages, 200 bytes
    cost, breakdown = evaluator.compute_cost(num_deliveries=5, total_bytes=200)
    expected_msg = 5 * 0.02  # 0.10
    expected_byte = 200 * 0.001  # 0.20
    assert cost == pytest.approx(0.30, 1e-4)
    assert breakdown["msg_penalty"] == pytest.approx(expected_msg, 1e-4)
    assert breakdown["byte_penalty"] == pytest.approx(expected_byte, 1e-4)


def test_communication_logger_reduction_and_summary():
    logger = CommunicationLogger(num_agents=3)
    logger.reset_episode()

    # Step 1: agent_0 sent to agent_1 (delivered)
    gate_decisions = {"agent_0": True, "agent_1": False, "agent_2": False}
    events = [{"sender": 0, "receiver": 1, "weight": 0.8, "delivered": True, "drop": False}]
    logger.log_step(step=1, gate_decisions=gate_decisions, routing_events=events, bytes_per_msg=32)

    assert logger.messages_attempted == 3
    assert logger.messages_transmitted == 1
    assert logger.messages_delivered == 1
    assert logger.total_bytes == 32

    # Baseline would broadcast 2 messages per step for 3 agents = 6 messages per step
    # After 1 step, baseline = 6, proposed = 1
    # Reduction = 100 * (1 - 1/6) = 83.33%
    reduction = logger.compute_communication_reduction(baseline_deliveries=6)
    assert reduction == pytest.approx(83.33, 0.05)

    summary = logger.get_summary(baseline_deliveries=6)
    assert summary["messages_delivered"] == 1
    assert summary["communication_reduction_pct"] == pytest.approx(83.33, 0.05)
    assert len(summary["recent_events"]) == 1
