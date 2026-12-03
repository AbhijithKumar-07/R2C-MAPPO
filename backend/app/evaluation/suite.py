"""
Comprehensive Evaluation & Ablation Suite for R2C-MAPPO and Baselines.
Evaluates trained checkpoints (and Heuristic-A*) under shared test layout seeds,
fleet sizes, packet-loss sweeps, delay sweeps, burst outages, finite bandwidth/range,
and component ablations with mean, std, and 95% confidence intervals.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional
import numpy as np

from backend.app.communication.channel import StochasticChannelSimulator
from backend.app.communication.link_model import ChannelConfig
from backend.app.communication.message_cache import AoIMessageCache
from backend.app.envs.layout_generator import TEST_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseEnv, WarehouseRewardConfig
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy


def mean_std_ci95(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci95, 4)}


def optional_mean_std_ci95(values: List[Optional[float]]) -> Dict[str, Any]:
    """Aggregates an optional metric (like PDR) over only the episodes where it is defined."""
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return {"mean": None, "std": None, "ci95": None, "defined_episodes": 0}
    st = mean_std_ci95(valid)
    return {**st, "defined_episodes": len(valid)}


def evaluate_policy_episodes(
    policy: Optional[R2CMAPPOPolicy],
    warehouse_config: WarehouseConfig,
    reward_config: WarehouseRewardConfig,
    channel_config: ChannelConfig,
    seeds: List[int],
    deterministic: bool = True,
    heuristic: Optional[HeuristicAStarPlanner] = None,
) -> Dict[str, Any]:
    """
    Runs deterministic evaluation episodes across `seeds` using identical environment
    and communication channel transitions.
    """
    if policy is not None:
        policy.set_eval_mode()

    ep_returns: List[float] = []
    ep_orders: List[float] = []
    ep_throughputs: List[float] = []
    ep_completion_times: List[float] = []
    ep_collisions: List[float] = []
    ep_collision_rates: List[float] = []
    ep_near_misses: List[float] = []
    ep_min_dists: List[float] = []
    ep_deadlocks: List[float] = []
    ep_att_msgs: List[float] = []
    ep_deliv_msgs: List[float] = []
    ep_att_bytes: List[float] = []
    ep_deliv_bytes: List[float] = []
    ep_drop_chan: List[float] = []
    ep_drop_queue: List[float] = []
    ep_drop_range: List[float] = []
    ep_expired: List[float] = []
    ep_in_queue: List[float] = []
    ep_bw_deferred: List[float] = []
    ep_stale_uses: List[float] = []
    ep_pdr: List[Optional[float]] = []
    ep_latency_ms: List[float] = []
    ep_aoi_ms: List[float] = []
    ep_pred_err: List[float] = []
    ep_comm_rate: List[float] = []

    for seed in seeds:
        env = WarehouseEnv(config=warehouse_config, reward_config=reward_config)
        obs_d, _ = env.reset(seed=seed)

        channel = StochasticChannelSimulator(ChannelConfig(**asdict(channel_config)))
        channel.reset(env.active_agent_ids, seed=seed * 17 + 3)

        msg_dim = policy.config.message_dim if policy is not None else 12
        max_age = policy.config.cache_max_age_steps if policy is not None else 10
        cache = AoIMessageCache(
            message_dim=msg_dim,
            cache_max_age_steps=max_age,
            step_duration_ms=channel_config.step_duration_ms,
            use_cache=policy.config.use_message_cache if policy is not None else False,
            use_aoi=policy.config.use_aoi_features if policy is not None else False,
            use_stale_prediction=policy.config.use_stale_prediction if policy is not None else False,
            cache_decay_alpha=policy.config.cache_decay_alpha if policy is not None else 0.25,
            unnorm_freshness_gate=policy.config.use_unnorm_freshness_gate if policy is not None else False,
        )
        cache.reset(env.active_agent_ids)

        N_max = warehouse_config.max_agents
        obs_dim = env.observation_dim
        state_dim = env.state_dim
        H = policy.config.hidden_dim if policy is not None else 64

        obs_b = np.zeros((1, N_max, obs_dim), dtype=np.float32)
        for aid, o in obs_d.items():
            obs_b[0, env.robots[aid].slot_idx] = o
        prev_obs_b = obs_b.copy()
        hidden_b = np.zeros((1, N_max, H), dtype=np.float32)
        last_send_step = np.full((1, N_max), -100, dtype=np.int64)

        ep_ret = 0.0
        n_active = max(len(env.active_agent_ids), 1)
        trigger_count = 0

        for step in range(warehouse_config.max_steps):
            if policy is not None:
                state_b = env.get_global_state()[None, :]
                mask_b = env.get_agent_mask()[None, :]
                step_out = policy.step_communication_and_act(
                    env_list=[env],
                    channels=[channel],
                    caches=[cache],
                    obs_batch=obs_b,
                    state_batch=state_b,
                    active_masks=mask_b,
                    hidden_states=hidden_b,
                    prev_obs_batch=prev_obs_b,
                    last_send_step=last_send_step,
                    current_steps=[env.current_step],
                    deterministic=deterministic,
                    update_norm=False,
                )
                hidden_b = step_out["next_hidden"]
                act_dict = {
                    aid: step_out["actions"][0, env.robots[aid].slot_idx]
                    for aid in env.active_agent_ids
                }
                comm_dec = step_out["comm_decisions_list"][0]
                trigger_count += sum(1 for aid in env.active_agent_ids if comm_dec[aid].get("send", False))
            elif heuristic is not None:
                act_dict, comm_dec = heuristic.select_actions(env)
                # Route heuristic comm through the channel if any
                txs = []
                for aid, cd in comm_dec.items():
                    if cd.get("send", False):
                        trigger_count += 1
                        rob = env.robots[aid]
                        for rec in cd.get("recipients", []):
                            txs.append(
                                {
                                    "sender": aid,
                                    "receiver": rec,
                                    "payload": np.zeros(msg_dim, dtype=np.float32),
                                    "state_summary": np.array([rob.pos[0], rob.pos[1], rob.vel[0], rob.vel[1]], dtype=np.float32),
                                    "bytes": cd.get("bytes", 48),
                                }
                            )
                pos_map = {aid: env.robots[aid].pos for aid in env.active_agent_ids}
                deliv, _ = channel.step(env.current_step, txs, pos_map, env.layout.racks if env.layout else None)
                for aid in env.active_agent_ids:
                    cache.update(aid, deliv.get(aid, []), env.current_step)
            else:
                act_dict = {aid: np.zeros(2, dtype=np.float32) for aid in env.active_agent_ids}
                comm_dec = {}

            next_obs_d, rew_d, term_d, trunc_d, _ = env.step(act_dict, comm_dec)
            ep_ret += float(sum(rew_d.values()) / n_active)

            prev_obs_b = obs_b.copy()
            obs_b = np.zeros((1, N_max, obs_dim), dtype=np.float32)
            for aid, o in next_obs_d.items():
                obs_b[0, env.robots[aid].slot_idx] = o

            if any(term_d.values()) or any(trunc_d.values()):
                break

        ep_m = env.get_episode_metrics()
        ch_m = channel.metrics.to_dict()
        steps = max(ep_m["steps"], 1)

        ep_returns.append(ep_ret)
        ep_orders.append(float(ep_m["completed_orders"]))
        ep_throughputs.append(float(ep_m["throughput_per_1k_steps"]))
        ep_completion_times.append(float(ep_m["mean_order_completion_steps"]))
        ep_collisions.append(float(ep_m["total_collisions"]))
        ep_collision_rates.append(float(ep_m["collisions_per_1k_robot_steps"]))
        ep_near_misses.append(float(ep_m["total_near_misses"]))
        ep_min_dists.append(float(ep_m["min_inter_robot_dist"]))
        ep_deadlocks.append(float(ep_m["deadlock_steps"]))
        ep_att_msgs.append(float(ch_m["attempted_messages"]))
        ep_deliv_msgs.append(float(ch_m["delivered_messages"]))
        ep_att_bytes.append(float(ch_m["attempted_bytes"]))
        ep_deliv_bytes.append(float(ch_m["delivered_bytes"]))
        ep_drop_chan.append(float(ch_m["dropped_channel_messages"]))
        ep_drop_queue.append(float(ch_m["dropped_queue_messages"]))
        ep_drop_range.append(float(ch_m["dropped_range_messages"]))
        ep_expired.append(float(ch_m["expired_messages"]))
        ep_in_queue.append(float(ch_m.get("in_queue_messages", 0)))
        ep_bw_deferred.append(float(ch_m.get("bandwidth_deferred_events", 0)))
        ep_stale_uses.append(float(ch_m["stale_uses"]))
        ep_pdr.append(ch_m["packet_delivery_ratio"])
        ep_latency_ms.append(float(ch_m["mean_latency_ms"]))
        ep_aoi_ms.append(float(ch_m["mean_aoi_ms"]))
        ep_pred_err.append(float(ch_m["mean_prediction_error"]))
        ep_comm_rate.append(float(trigger_count / max(steps * n_active, 1)))

    return {
        "num_episodes": len(seeds),
        "mean_return": mean_std_ci95(ep_returns)["mean"],
        "return_stats": mean_std_ci95(ep_returns),
        "mean_completed_orders": mean_std_ci95(ep_orders)["mean"],
        "orders_stats": mean_std_ci95(ep_orders),
        "throughput_stats": mean_std_ci95(ep_throughputs),
        "completion_time_stats": mean_std_ci95(ep_completion_times),
        "mean_collisions": mean_std_ci95(ep_collisions)["mean"],
        "collisions_stats": mean_std_ci95(ep_collisions),
        "collision_rate_stats": mean_std_ci95(ep_collision_rates),
        "near_miss_stats": mean_std_ci95(ep_near_misses),
        "min_dist_stats": mean_std_ci95(ep_min_dists),
        "deadlock_stats": mean_std_ci95(ep_deadlocks),
        "mean_attempted_messages": mean_std_ci95(ep_att_msgs)["mean"],
        "attempted_messages_stats": mean_std_ci95(ep_att_msgs),
        "delivered_messages_stats": mean_std_ci95(ep_deliv_msgs),
        "attempted_bytes_stats": mean_std_ci95(ep_att_bytes),
        "delivered_bytes_stats": mean_std_ci95(ep_deliv_bytes),
        "dropped_channel_stats": mean_std_ci95(ep_drop_chan),
        "dropped_queue_stats": mean_std_ci95(ep_drop_queue),
        "dropped_range_stats": mean_std_ci95(ep_drop_range),
        "expired_messages_stats": mean_std_ci95(ep_expired),
        "in_queue_messages_stats": mean_std_ci95(ep_in_queue),
        "bandwidth_deferred_stats": mean_std_ci95(ep_bw_deferred),
        "stale_uses_stats": mean_std_ci95(ep_stale_uses),
        "pdr_stats": optional_mean_std_ci95(ep_pdr),
        "latency_ms_stats": mean_std_ci95(ep_latency_ms),
        "aoi_ms_stats": mean_std_ci95(ep_aoi_ms),
        "prediction_error_stats": mean_std_ci95(ep_pred_err),
        "comm_rate_stats": mean_std_ci95(ep_comm_rate),
    }


def build_robustness_suite() -> List[Dict[str, Any]]:
    """Standardized evaluation conditions covering loss, delay, burst, bandwidth/range, and layout/fleet."""
    return [
        {"name": "ideal", "channel": ChannelConfig(channel_mode="ideal")},
        {"name": "loss_5pct", "channel": ChannelConfig(channel_mode="bernoulli", packet_drop_prob=0.05)},
        {"name": "loss_10pct", "channel": ChannelConfig(channel_mode="bernoulli", packet_drop_prob=0.10)},
        {"name": "loss_20pct", "channel": ChannelConfig(channel_mode="bernoulli", packet_drop_prob=0.20)},
        {"name": "loss_30pct", "channel": ChannelConfig(channel_mode="bernoulli", packet_drop_prob=0.30)},
        {"name": "delay_50ms", "channel": ChannelConfig(channel_mode="ideal", delay_ms_choices=(50.0,))},
        {"name": "delay_100ms", "channel": ChannelConfig(channel_mode="ideal", delay_ms_choices=(100.0,))},
        {"name": "delay_200ms", "channel": ChannelConfig(channel_mode="ideal", delay_ms_choices=(200.0,))},
        {"name": "burst_ge", "channel": ChannelConfig(channel_mode="gilbert_elliott", ge_p_good_to_bad=0.08, ge_p_bad_to_good=0.25, ge_drop_good=0.02, ge_drop_bad=0.70)},
        {"name": "bw_limited_256B", "channel": ChannelConfig(channel_mode="ideal", bandwidth_bytes_per_step=256, queue_capacity_packets=16)},
        {"name": "combined_stress", "channel": ChannelConfig(channel_mode="combined", packet_drop_prob=0.15, delay_ms_choices=(50.0, 100.0), bandwidth_bytes_per_step=512, comm_range=1.2)},
    ]
