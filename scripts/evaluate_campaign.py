"""
Unified Multi-Seed Research Evaluation & Progression Script (250k / 500k).
Evaluates all 8 RL algorithms (across 3 seeds) plus Heuristic-A* on held-out
TEST_LAYOUT_SEEDS across robustness scenarios, extended communication stress,
and layout/fleet generalization; computes statistical tests (paired t-test,
Wilcoxon, Cohen's d, Holm-Bonferroni) and progression comparisons across budgets.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.layout_generator import TEST_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.evaluation.suite import (
    build_robustness_suite,
    evaluate_policy_episodes,
    mean_std_ci95,
    optional_mean_std_ci95,
)
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy


CORE_ALGORITHMS: List[Tuple[str, str]] = [
    ("IPPO", "ippo"),
    ("MAPPO (No Comm)", "mappo"),
    ("Dense MAPPO", "dense_mappo"),
    ("IC3Net-Style MAPPO", "ic3net_mappo"),
    ("TarMAC-Style MAPPO", "tarmac_mappo"),
    ("TGN-APC-Style MAPPO", "tgn_apc_mappo"),
    ("MA-DyRoLT-Style MAPPO", "ma_dyrolt_mappo"),
    ("R2C-MAPPO (Ours)", "r2c_mappo"),
]


def build_extended_scenarios() -> List[Dict[str, Any]]:
    """Extra stress scenarios requested for deep 500k communication/safety eval."""
    return [
        {
            "name": "ttl_short_4",
            "channel": ChannelConfig(channel_mode="ideal", delay_ms_choices=(100.0,), message_ttl_steps=4),
        },
        {
            "name": "ttl_short_2",
            "channel": ChannelConfig(channel_mode="gilbert_elliott", delay_ms_choices=(50.0, 100.0), message_ttl_steps=2),
        },
        {
            "name": "comm_range_09",
            "channel": ChannelConfig(channel_mode="ideal", comm_range=0.9, occlusion_drop_per_rack=0.15),
        },
    ]


def build_env_stress_scenarios(max_steps: int) -> List[Dict[str, Any]]:
    """Warehouse environment stress cases (congestion, dynamic obstacles, fleet=8)."""
    default_ge = ChannelConfig(
        channel_mode="gilbert_elliott",
        ge_p_good_to_bad=0.05,
        ge_p_bad_to_good=0.30,
        ge_drop_good=0.02,
        ge_drop_bad=0.60,
        delay_ms_choices=(0.0, 50.0),
        bandwidth_bytes_per_step=1024,
    )
    return [
        {
            "name": "high_congestion",
            "wh": WarehouseConfig(
                num_agents=6,
                max_agents=8,
                layout_preset="bottleneck",
                seed_pool=TEST_LAYOUT_SEEDS[:200],
                max_steps=max_steps,
                order_arrival_prob=0.14,
            ),
            "channel": default_ge,
        },
        {
            "name": "dynamic_obstacles_heavy",
            "wh": WarehouseConfig(
                num_agents=4,
                max_agents=8,
                layout_preset="medium",
                seed_pool=TEST_LAYOUT_SEEDS[:200],
                max_steps=max_steps,
                num_static_obstacles=4,
                num_forklifts=4,
                forklift_speed=0.030,
            ),
            "channel": default_ge,
        },
        {
            "name": "fleet_8_medium",
            "wh": WarehouseConfig(
                num_agents=8,
                max_agents=8,
                layout_preset="medium",
                seed_pool=TEST_LAYOUT_SEEDS[:200],
                max_steps=max_steps,
            ),
            "channel": default_ge,
        },
    ]


def summarize_distribution(vals: List[float]) -> Dict[str, float]:
    """Compute mean, std, median, min, max, iqr, and ci95."""
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0, "ci95": 0.0}
    st = mean_std_ci95(vals)
    q75, q25 = np.percentile(arr, [75, 25]) if len(arr) > 1 else (arr[0], arr[0])
    return {
        "mean": float(st["mean"]),
        "std": float(st["std"]),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "iqr": float(q75 - q25),
        "ci95": float(st["ci95"]),
    }


def extract_eval_row(
    label: str,
    alg: str,
    scenario: str,
    seeds_count: int,
    eval_list: List[Dict[str, Any]],
    wall_list: List[float],
    num_episodes: int,
    max_steps: int,
    seed_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Aggregate multi-seed evaluation results into one flat research table row."""
    rets = [e["mean_return"] for e in eval_list]
    ords = [e["mean_completed_orders"] for e in eval_list]
    thru = [e["throughput_stats"]["mean"] for e in eval_list]
    comp_t = [e["completion_time_stats"]["mean"] for e in eval_list]
    colls = [e["mean_collisions"] for e in eval_list]
    crates = [e["collision_rate_stats"]["mean"] for e in eval_list]
    near_m = [e["near_miss_stats"]["mean"] for e in eval_list]
    min_d = [e["min_dist_stats"]["mean"] for e in eval_list]
    deadl = [e["deadlock_stats"]["mean"] for e in eval_list]
    att_m = [e["mean_attempted_messages"] for e in eval_list]
    del_m = [e["delivered_messages_stats"]["mean"] for e in eval_list]
    drop_c = [e["dropped_channel_stats"]["mean"] for e in eval_list]
    drop_q = [e["dropped_queue_stats"]["mean"] for e in eval_list]
    drop_r = [e["dropped_range_stats"]["mean"] for e in eval_list]
    exp_m = [e["expired_messages_stats"]["mean"] for e in eval_list]
    stale_u = [e["stale_uses_stats"]["mean"] for e in eval_list]
    att_b = [e["attempted_bytes_stats"]["mean"] for e in eval_list]
    del_b = [e["delivered_bytes_stats"]["mean"] for e in eval_list]
    pdrs = [e["pdr_stats"]["mean"] for e in eval_list]
    lats = [e["latency_ms_stats"]["mean"] for e in eval_list]
    aois = [e["aoi_ms_stats"]["mean"] for e in eval_list]
    crates_c = [e["comm_rate_stats"]["mean"] for e in eval_list]
    perrs = [e["prediction_error_stats"]["mean"] for e in eval_list]

    r_st = summarize_distribution(rets)
    o_st = summarize_distribution(ords)
    c_st = summarize_distribution(colls)
    p_st = optional_mean_std_ci95(pdrs)
    total_wall = float(np.sum(wall_list)) if wall_list else 0.0
    total_steps = max(len(eval_list) * num_episodes * max_steps, 1)

    row: Dict[str, Any] = {
        "model": label,
        "algorithm": alg,
        "scenario": scenario,
        "seeds": seeds_count,
        "return_mean": r_st["mean"],
        "return_std": r_st["std"],
        "return_median": r_st["median"],
        "return_min": r_st["min"],
        "return_max": r_st["max"],
        "return_iqr": r_st["iqr"],
        "return_ci95": r_st["ci95"],
        "orders_mean": o_st["mean"],
        "orders_std": o_st["std"],
        "orders_ci95": o_st["ci95"],
        "throughput_1k": float(np.mean(thru)),
        "completion_steps_mean": float(np.mean(comp_t)),
        "collisions_mean": c_st["mean"],
        "collisions_std": c_st["std"],
        "coll_rate_1k": float(np.mean(crates)),
        "near_misses_mean": float(np.mean(near_m)),
        "min_inter_robot_dist_mean": float(np.mean(min_d)),
        "deadlock_steps_mean": float(np.mean(deadl)),
        "attempted_msgs": float(np.mean(att_m)),
        "delivered_msgs": float(np.mean(del_m)),
        "dropped_channel_msgs": float(np.mean(drop_c)),
        "dropped_queue_msgs": float(np.mean(drop_q)),
        "dropped_range_msgs": float(np.mean(drop_r)),
        "expired_msgs": float(np.mean(exp_m)),
        "stale_uses": float(np.mean(stale_u)),
        "attempted_bytes": float(np.mean(att_b)),
        "delivered_bytes": float(np.mean(del_b)),
        "pdr": p_st["mean"],
        "latency_ms": float(np.mean(lats)),
        "aoi_ms": float(np.mean(aois)),
        "comm_rate": float(np.mean(crates_c)),
        "pred_error": float(np.mean(perrs)),
        "eval_wall_s": round(total_wall, 3),
        "sim_steps_per_sec": round(total_steps / max(total_wall, 1e-6), 2),
        "ms_per_sim_step": round((total_wall * 1000.0) / total_steps, 3),
    }
    if seed_ids and len(seed_ids) == len(rets):
        row["per_seed_returns"] = {str(s): round(float(v), 4) for s, v in zip(seed_ids, rets)}
        row["per_seed_orders"] = {str(s): round(float(v), 4) for s, v in zip(seed_ids, ords)}
        row["per_seed_collisions"] = {str(s): round(float(v), 4) for s, v in zip(seed_ids, colls)}
    return row


def compute_paired_stats(per_seed_metric: Dict[str, Dict[str, List[float]]], metric_name: str) -> List[Dict[str, Any]]:
    """Compute paired t-test, Wilcoxon (if >= 3), Cohen's d, and Holm-Bonferroni correction."""
    raw_tests: List[Dict[str, Any]] = []
    if "r2c_mappo" not in per_seed_metric:
        return raw_tests
    for sc_name, r2c_vals in per_seed_metric["r2c_mappo"].items():
        for _, base_alg in CORE_ALGORITHMS:
            if base_alg == "r2c_mappo":
                continue
            base_vals = per_seed_metric.get(base_alg, {}).get(sc_name, [])
            if len(r2c_vals) >= 2 and len(r2c_vals) == len(base_vals):
                diff = np.asarray(r2c_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
                std_d = float(np.std(diff, ddof=1))
                t_stat, p_val = stats.ttest_rel(r2c_vals, base_vals)
                if std_d == 0.0:
                    t_stat, p_val = (0.0, 1.0)
                cohen_d = float(np.mean(diff) / (std_d + 1e-8))
                w_p = None
                try:
                    if np.any(diff != 0):
                        _, w_p_val = stats.wilcoxon(diff)
                        w_p = round(float(w_p_val), 5)
                except Exception:
                    w_p = None
                raw_tests.append(
                    {
                        "metric": metric_name,
                        "scenario": sc_name,
                        "comparison": f"r2c_mappo vs {base_alg}",
                        "n_seeds": len(r2c_vals),
                        "r2c_mean": round(float(np.mean(r2c_vals)), 4),
                        "base_mean": round(float(np.mean(base_vals)), 4),
                        "mean_diff": round(float(np.mean(diff)), 4),
                        "diff_std": round(std_d, 4),
                        "t_stat": round(float(t_stat), 4),
                        "p_value": round(float(p_val), 5),
                        "wilcoxon_p": w_p,
                        "cohen_d": round(cohen_d, 4),
                    }
                )
    # Holm-Bonferroni per scenario across the 7 comparisons
    by_sc: Dict[str, List[Dict[str, Any]]] = {}
    for item in raw_tests:
        by_sc.setdefault(item["scenario"], []).append(item)
    for sc_items in by_sc.values():
        ordered = sorted(sc_items, key=lambda x: x["p_value"])
        m = len(ordered)
        running_max = 0.0
        for rank_idx, item in enumerate(ordered):
            adj = min(1.0, item["p_value"] * (m - rank_idx))
            running_max = max(running_max, adj)
            item["holm_p_value"] = round(float(running_max), 5)
            item["significant_holm_05"] = bool(running_max < 0.05)
    return raw_tests


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    # Exclude nested dicts from flat CSVs
    keys = [k for k in rows[0].keys() if not isinstance(rows[0][k], dict)]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 250k/500k research campaign runs.")
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--stage", type=str, default="250k")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    parser.add_argument("--checkpoint-kind", type=str, default="best_val", choices=["best_val", "final", "latest"])
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--gen-episodes", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--extended", action="store_true", help="Include TTL/range/congestion/dynamic obstacle stress tests")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_seeds = TEST_LAYOUT_SEEDS[: args.eval_episodes]
    gen_seeds = TEST_LAYOUT_SEEDS[: args.gen_episodes]
    rw_cfg = WarehouseRewardConfig()

    test_wh = WarehouseConfig(
        num_agents=4,
        max_agents=8,
        layout_preset="medium",
        seed_pool=TEST_LAYOUT_SEEDS[:200],
        max_steps=args.max_steps,
    )
    train_channel = ChannelConfig(
        channel_mode="gilbert_elliott",
        ge_p_good_to_bad=0.05,
        ge_p_bad_to_good=0.30,
        ge_drop_good=0.02,
        ge_drop_bad=0.60,
        delay_ms_choices=(0.0, 50.0),
        step_duration_ms=50.0,
        bandwidth_bytes_per_step=1024,
    )

    scenarios = build_robustness_suite()
    if args.extended:
        scenarios = scenarios + build_extended_scenarios()

    # Verify checkpoints first
    ckpt_map: Dict[str, List[Tuple[int, Path]]] = {}
    for label, alg in CORE_ALGORITHMS:
        ckpt_map[alg] = []
        for s in args.seeds:
            p = runs_dir / alg / f"seed_{s}" / "checkpoints" / f"{args.checkpoint_kind}.pt"
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            ckpt_map[alg].append((s, p))

    # Load policies once per seed? Better load one at a time or per alg to keep RAM small (~200 MB)
    comp_rows: List[Dict[str, Any]] = []
    per_seed_returns: Dict[str, Dict[str, List[float]]] = {}
    per_seed_orders: Dict[str, Dict[str, List[float]]] = {}
    per_seed_collisions: Dict[str, Dict[str, List[float]]] = {}

    print(f"=== {args.stage.upper()} HELD-OUT BENCHMARK & ROBUSTNESS ({args.eval_episodes} eps, {args.checkpoint_kind}.pt) ===")
    for sc in scenarios:
        t0 = time.time()
        ev_h = evaluate_policy_episodes(
            None, test_wh, rw_cfg, sc["channel"], seeds=test_seeds, deterministic=True,
            heuristic=HeuristicAStarPlanner("none"),
        )
        comp_rows.append(
            extract_eval_row(
                "Heuristic-A*", "heuristic_astar", sc["name"], 1,
                [ev_h], [time.time() - t0], args.eval_episodes, args.max_steps,
            )
        )

    for label, alg in CORE_ALGORITHMS:
        per_seed_returns[alg] = {}
        per_seed_orders[alg] = {}
        per_seed_collisions[alg] = {}
        policies = [(s, R2CMAPPOPolicy.load_checkpoint(p, load_optimizers=False)) for s, p in ckpt_map[alg]]
        for sc in scenarios:
            evs, walls = [], []
            for s, pol in policies:
                t0 = time.time()
                ev = evaluate_policy_episodes(
                    pol, test_wh, rw_cfg, sc["channel"], seeds=test_seeds, deterministic=True
                )
                walls.append(time.time() - t0)
                evs.append(ev)
            per_seed_returns[alg][sc["name"]] = [e["mean_return"] for e in evs]
            per_seed_orders[alg][sc["name"]] = [e["mean_completed_orders"] for e in evs]
            per_seed_collisions[alg][sc["name"]] = [e["mean_collisions"] for e in evs]
            row = extract_eval_row(
                label, alg, sc["name"], len(policies), evs, walls,
                args.eval_episodes, args.max_steps, [s for s, _ in policies],
            )
            comp_rows.append(row)
            pdr_s = f"{row['pdr']:.3f}" if row["pdr"] is not None else "N/A"
            print(
                f"[{args.stage}] {label:22s} | {sc['name']:16s} | ret={row['return_mean']:6.2f}±{row['return_ci95']:.2f} "
                f"| ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f} | msgs={row['attempted_msgs']:6.1f} | pdr={pdr_s}"
            )
        del policies

    if args.extended:
        env_stresses = build_env_stress_scenarios(args.max_steps)
        for esc in env_stresses:
            t0 = time.time()
            ev_h = evaluate_policy_episodes(
                None, esc["wh"], rw_cfg, esc["channel"], seeds=test_seeds, deterministic=True,
                heuristic=HeuristicAStarPlanner("none"),
            )
            comp_rows.append(
                extract_eval_row(
                    "Heuristic-A*", "heuristic_astar", esc["name"], 1,
                    [ev_h], [time.time() - t0], args.eval_episodes, args.max_steps,
                )
            )
        for label, alg in CORE_ALGORITHMS:
            policies = [(s, R2CMAPPOPolicy.load_checkpoint(p, load_optimizers=False)) for s, p in ckpt_map[alg]]
            for esc in env_stresses:
                evs, walls = [], []
                for s, pol in policies:
                    t0 = time.time()
                    ev = evaluate_policy_episodes(
                        pol, esc["wh"], rw_cfg, esc["channel"], seeds=test_seeds, deterministic=True
                    )
                    walls.append(time.time() - t0)
                    evs.append(ev)
                per_seed_returns[alg][esc["name"]] = [e["mean_return"] for e in evs]
                per_seed_orders[alg][esc["name"]] = [e["mean_completed_orders"] for e in evs]
                per_seed_collisions[alg][esc["name"]] = [e["mean_collisions"] for e in evs]
                row = extract_eval_row(
                    label, alg, esc["name"], len(policies), evs, walls,
                    args.eval_episodes, args.max_steps, [s for s, _ in policies],
                )
                comp_rows.append(row)
                print(
                    f"[{args.stage}-ENV] {label:22s} | {esc['name']:22s} | ret={row['return_mean']:6.2f} "
                    f"| ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f}"
                )
            del policies

    # Flush benchmark immediately before generalization sweep
    write_csv(out_dir / f"comparisons_{args.stage}.csv", comp_rows)

    stat_tests = (
        compute_paired_stats(per_seed_returns, "return")
        + compute_paired_stats(per_seed_orders, "orders")
        + compute_paired_stats(per_seed_collisions, "collisions")
    )
    (out_dir / f"statistical_tests_{args.stage}.json").write_text(json.dumps(stat_tests, indent=2))

    # Generalization matrix across ALL 8 algorithms x 4 presets x [2, 4, 6, 8]
    print(f"\n=== {args.stage.upper()} GENERALIZATION MATRIX (ALL 8 ALGOS x 4 PRESETS x N=2,4,6,8) ===")
    gen_rows: List[Dict[str, Any]] = []
    for label, alg in CORE_ALGORITHMS:
        policies = [(s, R2CMAPPOPolicy.load_checkpoint(p, load_optimizers=False)) for s, p in ckpt_map[alg]]
        for preset in ("small", "medium", "large", "bottleneck"):
            for n_ag in (2, 4, 6, 8):
                g_wh = WarehouseConfig(
                    num_agents=n_ag,
                    max_agents=8,
                    layout_preset=preset,
                    seed_pool=TEST_LAYOUT_SEEDS[:200],
                    max_steps=args.max_steps,
                )
                evs, walls = [], []
                for s, pol in policies:
                    t0 = time.time()
                    ev = evaluate_policy_episodes(
                        pol, g_wh, rw_cfg, train_channel, seeds=gen_seeds, deterministic=True
                    )
                    walls.append(time.time() - t0)
                    evs.append(ev)
                row = extract_eval_row(
                    label, alg, f"{preset}_N{n_ag}", len(policies), evs, walls,
                    args.gen_episodes, args.max_steps, [s for s, _ in policies],
                )
                row["preset"] = preset
                row["num_agents"] = n_ag
                gen_rows.append(row)
        del policies
        print(f"[{args.stage}-GEN] Completed 16 generalization cells for {label}")

    write_csv(out_dir / f"generalization_{args.stage}.csv", gen_rows)

    payload = {
        "meta": {
            "stage": args.stage,
            "runs_dir": str(runs_dir),
            "checkpoint_kind": args.checkpoint_kind,
            "seeds": args.seeds,
            "eval_episodes_per_scenario": args.eval_episodes,
            "gen_episodes_per_cell": args.gen_episodes,
            "max_steps": args.max_steps,
            "max_agents_constraint": 8,
        },
        "comparisons": comp_rows,
        "generalization": gen_rows,
        "statistical_tests": stat_tests,
    }
    (out_dir / f"evaluation_results_{args.stage}.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete {args.stage} evaluation results -> {out_dir}")


if __name__ == "__main__":
    main()
