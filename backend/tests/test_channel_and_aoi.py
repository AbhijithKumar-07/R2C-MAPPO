"""
Tests for Phases 4 & 5:
- Directed stochastic communication channel (Bernoulli, Gilbert-Elliott burst, delay, queue, bandwidth, expiry)
- AoI message cache, source-timestamp AoI growth/reset, constant-velocity prediction, uncertainty growth
"""

import numpy as np
import pytest

from backend.app.communication.channel import StochasticChannelSimulator
from backend.app.communication.link_model import ChannelConfig
from backend.app.communication.message_cache import AoIMessageCache


def test_ideal_channel_immediate_delivery():
    cfg = ChannelConfig(channel_mode="ideal", delay_ms_choices=(0.0,), step_duration_ms=50.0)
    ch = StochasticChannelSimulator(cfg)
    ch.reset(["agent_0", "agent_1"], seed=10)

    payload = np.ones(8, dtype=np.float32) * 0.5
    delivered, events = ch.step(
        current_step=1,
        transmissions=[
            {"sender": "agent_0", "receiver": "agent_1", "payload": payload, "bytes": 48}
        ],
    )
    assert "agent_1" in delivered and len(delivered["agent_1"]) == 1
    assert delivered["agent_1"][0].gen_step == 1
    assert ch.metrics.attempted_messages == 1
    assert ch.metrics.delivered_messages == 1
    assert ch.metrics.packet_delivery_ratio == pytest.approx(1.0)


def test_bernoulli_drop_never_delivers_and_updates_causal_ack():
    cfg = ChannelConfig(channel_mode="bernoulli", packet_drop_prob=1.0)
    ch = StochasticChannelSimulator(cfg)
    ch.reset(["agent_0", "agent_1"], seed=42)

    delivered, _ = ch.step(
        current_step=1,
        transmissions=[
            {"sender": "agent_0", "receiver": "agent_1", "payload": np.ones(8, dtype=np.float32), "bytes": 48}
        ],
    )
    assert len(delivered) == 0
    assert ch.metrics.attempted_messages == 1
    assert ch.metrics.delivered_messages == 0
    assert ch.metrics.dropped_channel_messages == 1
    rel, _ = ch.link_model.get_observable_link_features("agent_0", "agent_1", current_step=1)
    assert rel < 1.0


def test_gilbert_elliott_burst_loss_behavior():
    cfg = ChannelConfig(
        channel_mode="gilbert_elliott",
        ge_p_good_to_bad=0.25,
        ge_p_bad_to_good=0.20,
        ge_drop_good=0.0,
        ge_drop_bad=1.0,
        seed=123,
    )
    ch = StochasticChannelSimulator(cfg)
    ch.reset(["agent_0", "agent_1"], seed=123)

    statuses = []
    for step in range(1, 80):
        deliv, _ = ch.step(
            current_step=step,
            transmissions=[
                {"sender": "agent_0", "receiver": "agent_1", "payload": np.zeros(8, dtype=np.float32), "bytes": 48}
            ],
        )
        statuses.append(1 if "agent_1" in deliv else 0)

    # Expect both successful and dropped intervals (bursts)
    assert 0 < sum(statuses) < len(statuses)
    assert ch.metrics.dropped_channel_messages > 0
    assert ch.metrics.delivered_messages > 0


def test_delayed_delivery_queue_overflow_and_expiration():
    # Delay of 100 ms at 50 ms/step = 2 steps delay; bandwidth cap 48 bytes/step; TTL = 3 steps
    cfg = ChannelConfig(
        channel_mode="ideal",
        delay_ms_choices=(100.0,),
        step_duration_ms=50.0,
        bandwidth_bytes_per_step=48,
        queue_capacity_packets=3,
        message_ttl_steps=3,
    )
    ch = StochasticChannelSimulator(cfg)
    ch.reset(["agent_0", "agent_1", "agent_2"], seed=7)

    # Submit 4 packets at step 1 -> queue capacity 3 drops 4th packet
    txs = [
        {"sender": "agent_0", "receiver": "agent_1", "payload": np.ones(8, dtype=np.float32), "bytes": 48},
        {"sender": "agent_0", "receiver": "agent_2", "payload": np.ones(8, dtype=np.float32), "bytes": 48},
        {"sender": "agent_1", "receiver": "agent_2", "payload": np.ones(8, dtype=np.float32), "bytes": 48},
        {"sender": "agent_2", "receiver": "agent_0", "payload": np.ones(8, dtype=np.float32), "bytes": 48},
    ]
    d1, _ = ch.step(current_step=1, transmissions=txs)
    assert len(d1) == 0  # Delayed by 2 steps
    assert ch.metrics.dropped_queue_messages == 1

    d2, _ = ch.step(current_step=2, transmissions=[])
    assert len(d2) == 0  # Still in transit

    # Step 3: 1 packet delivered (bandwidth = 48 B/step), 2 remain queued
    d3, _ = ch.step(current_step=3, transmissions=[])
    assert sum(len(v) for v in d3.values()) == 1
    assert ch.metrics.mean_latency_ms == pytest.approx(100.0)

    # Step 4: 1 more packet delivered (age=3 <= ttl=3)
    d4, _ = ch.step(current_step=4, transmissions=[])
    assert sum(len(v) for v in d4.values()) == 1

    # Step 5: remaining packet has age = 5 - 1 = 4 > ttl=3 -> expired!
    d5, _ = ch.step(current_step=5, transmissions=[])
    assert sum(len(v) for v in d5.values()) == 0
    assert ch.metrics.expired_messages == 1


def test_aoi_cache_freshness_prediction_and_expiration():
    cfg = ChannelConfig(channel_mode="ideal", delay_ms_choices=(50.0,), step_duration_ms=50.0)
    ch = StochasticChannelSimulator(cfg)
    ch.reset(["agent_0", "agent_1"], seed=5)

    cache = AoIMessageCache(
        message_dim=4,
        cache_max_age_steps=4,
        step_duration_ms=50.0,
        use_cache=True,
        use_aoi=True,
        use_stale_prediction=True,
        sigma_0=0.02,
        process_noise_q=0.05,
    )
    cache.reset(["agent_0", "agent_1"])

    # agent_0 moves along +x at 0.1 per step; sends packet generated at step 1 (pos=[0,0], vel=[0.1,0])
    state_summary = np.array([0.0, 0.0, 0.1, 0.0], dtype=np.float32)
    payload = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    d1, _ = ch.step(1, [{"sender": "agent_0", "receiver": "agent_1", "payload": payload, "state_summary": state_summary, "bytes": 32}])
    cache.update("agent_1", d1.get("agent_1", []), current_step=1)
    est1 = cache.get_neighbor_estimate("agent_1", "agent_0", current_step=1)
    assert not est1.has_data  # Packet still delayed by 1 step!

    # Step 2: packet arrives (gen_step=1, recv_step=2 -> AoI = 1 step = 50 ms)
    d2, _ = ch.step(2, [])
    cache.update("agent_1", d2.get("agent_1", []), current_step=2)
    est2 = cache.get_neighbor_estimate("agent_1", "agent_0", current_step=2)
    assert est2.has_data and est2.is_fresh
    assert est2.aoi_steps == pytest.approx(1.0)
    assert est2.aoi_ms == pytest.approx(50.0)
    # CV prediction: [0,0] + [0.1,0] * 1 = [0.1, 0]
    assert np.allclose(est2.predicted_pos, [0.1, 0.0])

    # Step 4: no new message -> stale cache reuse, AoI = 3 steps = 150 ms, CV pred = [0.3, 0]
    cache.update("agent_1", [], current_step=4)
    est4 = cache.get_neighbor_estimate("agent_1", "agent_0", current_step=4)
    assert est4.has_data and est4.is_stale_reuse
    assert est4.aoi_steps == pytest.approx(3.0)
    assert est4.uncertainty > est2.uncertainty
    assert np.allclose(est4.predicted_pos, [0.3, 0.0])

    # Step 6: AoI = 5 > cache_max_age_steps(4) -> expired!
    cache.update("agent_1", [], current_step=6)
    est6 = cache.get_neighbor_estimate("agent_1", "agent_0", current_step=6)
    assert not est6.has_data and est6.is_expired


def test_pdr_undefined_when_zero_attempts():
    cfg = ChannelConfig(channel_mode="ideal")
    ch = StochasticChannelSimulator(cfg)
    ch.reset(["agent_0", "agent_1"], seed=1)
    ch.step(current_step=1, transmissions=[])
    assert ch.metrics.attempted_messages == 0
    assert ch.metrics.packet_delivery_ratio is None
    d = ch.metrics.to_dict()
    assert d["packet_delivery_ratio"] is None
    assert d["pdr_defined"] is False


def test_unnorm_freshness_gate_decays_stale_payloads_and_is_fleet_invariant():
    ch = StochasticChannelSimulator(ChannelConfig(channel_mode="ideal"))
    ch.reset(["agent_0", "agent_1", "agent_2"], seed=9)
    cache = AoIMessageCache(
        message_dim=4,
        cache_max_age_steps=10,
        step_duration_ms=50.0,
        use_cache=True,
        use_aoi=True,
        cache_decay_alpha=0.35,
        unnorm_freshness_gate=True,
    )
    cache.reset(["agent_0", "agent_1", "agent_2"])
    p_vec = np.ones(4, dtype=np.float32)

    # Fresh packet at step 1 from agent_0 (and identical fresh packet from agent_2)
    d1, _ = ch.step(
        1,
        [
            {"sender": "agent_0", "receiver": "agent_1", "payload": p_vec, "state_summary": np.zeros(4, dtype=np.float32), "bytes": 32},
            {"sender": "agent_2", "receiver": "agent_1", "payload": p_vec, "state_summary": np.zeros(4, dtype=np.float32), "bytes": 32},
        ],
    )
    cache.update("agent_1", d1.get("agent_1", []), current_step=1)
    agg_fresh = cache.aggregate_for_receiver("agent_1", ["agent_0", "agent_1", "agent_2"], current_step=1)
    assert float(np.linalg.norm(agg_fresh["aggregated_message"])) > 1.8  # bounded near norm([1,1,1,1])=2.0
    assert agg_fresh["fresh_gate"] > 0.95

    # Compare N=1 vs N=2 fresh peers: magnitude must remain bounded and fleet-size invariant
    agg_n1 = cache.aggregate_for_receiver("agent_1", ["agent_0", "agent_1"], current_step=1)
    assert np.allclose(agg_n1["aggregated_message"], agg_fresh["aggregated_message"], atol=1e-4)

    # At step 9 (AoI=8 steps): stale representations must genuinely attenuate well below 0.25 amplitude
    cache.update("agent_1", [], current_step=9)
    agg_stale = cache.aggregate_for_receiver("agent_1", ["agent_0", "agent_1", "agent_2"], current_step=9)
    assert agg_stale["fresh_gate"] < 0.15
    assert float(np.linalg.norm(agg_stale["aggregated_message"])) < 0.25 * float(np.linalg.norm(agg_fresh["aggregated_message"]))
