"""
Bottleneck & Partial-Observability Diagnostic Benchmark for Existing 500K Models.
Evaluates all 9 trained 500K policies (3 seeds each) + Heuristic-A* on congested
`bottleneck` (`N=6`) across impaired network regimes and occluded local sensing
(`sensor_range=0.35, lidar_range=0.28`), quantifying communication value vs IPPO.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.layout_generator import TEST_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.evaluation.suite import build_robustness_suite, evaluate_policy_episodes
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy
from scripts.evaluate_500k_complete import build_model_specs, default_ge_channel
from scripts.evaluate_campaign import compute_paired_stats, extract_eval_row, write_csv


def build_bottleneck_regimes(default_ch: ChannelConfig) -> List[Tuple[str, float, float, ChannelConfig]]:
    """Return (regime_name, sensor_range, lidar_range, channel_config) pairs."""
    by_name = {s["name"]: s["channel"] for s in build_robustness_suite()}
    return [
        ("bn_N6_ideal", 0.65, 0.45, by_name["ideal"]),
        ("bn_N6_default_ge", 0.65, 0.45, default_ch),
        ("bn_N6_burst_ge", 0.65, 0.45, by_name["burst_ge"]),
        ("bn_N6_bw_256B", 0.65, 0.45, by_name["bw_limited_256B"]),
        ("bn_N6_combined_stress", 0.65, 0.45, by_name["combined_stress"]),
        ("bn_N6_occluded_ge", 0.35, 0.28, default_ch),
        ("bn_N6_occluded_stress", 0.35, 0.28, by_name["combined_stress"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bottleneck N=6 & occluded sensing stress evaluation.")
    parser.add_argument("--output-dir", type=str, default="artifacts/research_suite/evaluation_500k_bottleneck")
    parser.add_argument("--checkpoint-kind", type=str, default="final", choices=["best_val", "final"])
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--num-agents", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=120)
    args = parser.parse_args()

    seeds = [42, 101, 202]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_seeds = TEST_LAYOUT_SEEDS[: args.eval_episodes]
    rw_cfg = WarehouseRewardConfig()
    default_ch = default_ge_channel()
    regimes = build_bottleneck_regimes(default_ch)
    specs = build_model_specs(args.checkpoint_kind)

    rows: List[Dict[str, Any]] = []
    per_seed_returns: Dict[str, Dict[str, List[float]]] = {}
    per_seed_orders: Dict[str, Dict[str, List[float]]] = {}
    per_seed_collisions: Dict[str, Dict[str, List[float]]] = {}

    for reg_name, s_rng, l_rng, ch_cfg in regimes:
        wh = WarehouseConfig(
            num_agents=args.num_agents,
            max_agents=8,
            layout_preset="bottleneck",
            sensor_range=s_rng,
            lidar_range=l_rng,
            seed_pool=TEST_LAYOUT_SEEDS[:200],
            max_steps=args.max_steps,
        )
        t0 = time.time()
        ev_h = evaluate_policy_episodes(
            None, wh, rw_cfg, ch_cfg, seeds=test_seeds, deterministic=True,
            heuristic=HeuristicAStarPlanner("none"),
        )
        rows.append(
            extract_eval_row(
                "Heuristic-A*", "heuristic_astar", reg_name, 1,
                [ev_h], [time.time() - t0], args.eval_episodes, args.max_steps,
            )
        )

    for label, alg_key, base_dir, th_override, has_comm in specs:
        per_seed_returns[alg_key] = {}
        per_seed_orders[alg_key] = {}
        per_seed_collisions[alg_key] = {}
        policies: List[R2CMAPPOPolicy] = []
        for s in seeds:
            pol = R2CMAPPOPolicy.load_checkpoint(
                base_dir / f"seed_{s}" / "checkpoints" / f"{args.checkpoint_kind}.pt",
                load_optimizers=False,
            )
            pol.set_eval_mode()
            if th_override is not None and pol.event_trigger is not None:
                pol.event_trigger.eval_threshold = th_override
            policies.append(pol)

        cached_by_sensor: Dict[Tuple[float, float], Tuple[List[Dict[str, Any]], List[float]]] = {}
        for reg_name, s_rng, l_rng, ch_cfg in regimes:
            wh = WarehouseConfig(
                num_agents=args.num_agents,
                max_agents=8,
                layout_preset="bottleneck",
                sensor_range=s_rng,
                lidar_range=l_rng,
                seed_pool=TEST_LAYOUT_SEEDS[:200],
                max_steps=args.max_steps,
            )
            s_key = (s_rng, l_rng)
            if not has_comm and s_key in cached_by_sensor:
                evs, walls = cached_by_sensor[s_key]
            else:
                evs, walls = [], []
                for pol in policies:
                    t_s = time.time()
                    evs.append(evaluate_policy_episodes(pol, wh, rw_cfg, ch_cfg, seeds=test_seeds, deterministic=True))
                    walls.append(time.time() - t_s)
                if not has_comm:
                    cached_by_sensor[s_key] = (evs, walls)

            per_seed_returns[alg_key][reg_name] = [e["mean_return"] for e in evs]
            per_seed_orders[alg_key][reg_name] = [e["mean_completed_orders"] for e in evs]
            per_seed_collisions[alg_key][reg_name] = [e["mean_collisions"] for e in evs]
            row = extract_eval_row(
                label, alg_key, reg_name, len(policies), evs, walls,
                args.eval_episodes, args.max_steps, seeds,
            )
            rows.append(row)
            pdr_s = f"{row['pdr']:.3f}" if row["pdr"] is not None else "N/A"
            print(
                f"[BN-N{args.num_agents}] {label:36s} | {reg_name:22s} | ret={row['return_mean']:6.2f}±{row['return_ci95']:.2f} "
                f"| ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f} | msgs={row['attempted_msgs']:6.1f} | pdr={pdr_s}",
                flush=True,
            )
        del policies

    write_csv(out_dir / f"bottleneck_stress_{args.checkpoint_kind}.csv", rows)
    stat_tests = (
        compute_paired_stats(per_seed_returns, "return")
        + compute_paired_stats(per_seed_orders, "orders")
        + compute_paired_stats(per_seed_collisions, "collisions")
    )
    (out_dir / f"bottleneck_stats_{args.checkpoint_kind}.json").write_text(json.dumps(stat_tests, indent=2))
    print(f"Saved bottleneck diagnostic suite -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
