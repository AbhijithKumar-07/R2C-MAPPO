"""
CLI Evaluation & Robustness Sweep Script.
Evaluates trained checkpoints (and Heuristic-A*) on disjoint held-out TEST_LAYOUT_SEEDS
across network impairments, unseen layouts, and fleet sizes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.layout_generator import TEST_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.evaluation.suite import build_robustness_suite, evaluate_policy_episodes
from backend.app.rl.baselines.heuristic_planner import HeuristicAStarPlanner
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Checkpoints on Held-Out Test Scenarios")
    p.add_argument("--checkpoints", nargs="+", required=False, default=[],
                   help="Label=Path pairs, e.g. R2C-MAPPO=artifacts/runs/r2c/checkpoints/best_val.pt")
    p.add_argument("--include-heuristic", action="store_true")
    p.add_argument("--num-episodes", type=int, default=10)
    p.add_argument("--num-agents", type=int, default=4)
    p.add_argument("--max-agents", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--layout-preset", type=str, default="medium")
    p.add_argument("--robustness", action="store_true", help="Run full loss/delay/burst/bw stress matrix")
    p.add_argument("--fleet-sweep", type=int, nargs="*", default=None, help="e.g. 2 4 6")
    p.add_argument("--output-dir", type=str, default="artifacts/evaluation")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_seeds = TEST_LAYOUT_SEEDS[: args.num_episodes]
    wh_cfg = WarehouseConfig(
        num_agents=args.num_agents,
        max_agents=args.max_agents,
        layout_preset=args.layout_preset,
        seed_pool=TEST_LAYOUT_SEEDS[:200],
        max_steps=args.max_steps,
    )
    rw_cfg = WarehouseRewardConfig()

    models: List[Dict[str, Any]] = []
    if args.include_heuristic:
        models.append({"label": "Heuristic-A*", "policy": None, "heuristic": HeuristicAStarPlanner("none")})
    for spec in args.checkpoints:
        if "=" in spec:
            label, path_str = spec.split("=", 1)
        else:
            path_str = spec
            label = Path(path_str).parent.parent.name
        pol = R2CMAPPOPolicy.load_checkpoint(Path(path_str), load_optimizers=False)
        models.append({"label": label, "policy": pol, "heuristic": None})

    scenarios = build_robustness_suite() if args.robustness else [{"name": "ideal", "channel": ChannelConfig()}]
    all_rows: List[Dict[str, Any]] = []

    for m in models:
        for sc in scenarios:
            res = evaluate_policy_episodes(
                policy=m["policy"],
                warehouse_config=wh_cfg,
                reward_config=rw_cfg,
                channel_config=sc["channel"],
                seeds=test_seeds,
                deterministic=True,
                heuristic=m["heuristic"],
            )
            pdr_val = res["pdr_stats"]["mean"]
            row = {
                "model": m["label"],
                "scenario": sc["name"],
                "num_agents": args.num_agents,
                "layout_preset": args.layout_preset,
                "mean_return": res["mean_return"],
                "return_ci95": res["return_stats"]["ci95"],
                "mean_orders": res["mean_completed_orders"],
                "orders_ci95": res["orders_stats"]["ci95"],
                "throughput_1k": res["throughput_stats"]["mean"],
                "mean_collisions": res["mean_collisions"],
                "coll_rate_1k": res["collision_rate_stats"]["mean"],
                "attempted_msgs": res["mean_attempted_messages"],
                "delivered_msgs": res["delivered_messages_stats"]["mean"],
                "dropped_channel_msgs": res["dropped_channel_stats"]["mean"],
                "dropped_queue_msgs": res["dropped_queue_stats"]["mean"],
                "expired_msgs": res["expired_messages_stats"]["mean"],
                "in_queue_msgs": res["in_queue_messages_stats"]["mean"],
                "bw_deferred_events": res["bandwidth_deferred_stats"]["mean"],
                "attempted_bytes": res["attempted_bytes_stats"]["mean"],
                "pdr": pdr_val,
                "mean_latency_ms": res["latency_ms_stats"]["mean"],
                "mean_aoi_ms": res["aoi_ms_stats"]["mean"],
                "comm_rate": res["comm_rate_stats"]["mean"],
                "pred_error": res["prediction_error_stats"]["mean"],
            }
            all_rows.append(row)
            pdr_str = f"{row['pdr']:.3f}" if row["pdr"] is not None else "N/A"
            print(
                f"{row['model']:18s} | {row['scenario']:16s} | ret={row['mean_return']:6.2f} "
                f"| ord={row['mean_orders']:5.2f} | coll={row['mean_collisions']:5.2f} "
                f"| msgs={row['attempted_msgs']:6.1f} | pdr={pdr_str} | aoi={row['mean_aoi_ms']:.1f}ms"
            )

        if args.fleet_sweep:
            for n_ag in args.fleet_sweep:
                f_wh = WarehouseConfig(
                    num_agents=n_ag,
                    max_agents=args.max_agents,
                    layout_preset=args.layout_preset,
                    seed_pool=TEST_LAYOUT_SEEDS[:200],
                    max_steps=args.max_steps,
                )
                res = evaluate_policy_episodes(
                    policy=m["policy"],
                    warehouse_config=f_wh,
                    reward_config=rw_cfg,
                    channel_config=ChannelConfig(),
                    seeds=test_seeds,
                    deterministic=True,
                    heuristic=m["heuristic"],
                )
                all_rows.append(
                    {
                        "model": m["label"],
                        "scenario": f"fleet_{n_ag}",
                        "num_agents": n_ag,
                        "layout_preset": args.layout_preset,
                        "mean_return": res["mean_return"],
                        "return_ci95": res["return_stats"]["ci95"],
                        "mean_orders": res["mean_completed_orders"],
                        "orders_ci95": res["orders_stats"]["ci95"],
                        "throughput_1k": res["throughput_stats"]["mean"],
                        "mean_collisions": res["mean_collisions"],
                        "coll_rate_1k": res["collision_rate_stats"]["mean"],
                        "attempted_msgs": res["mean_attempted_messages"],
                        "delivered_msgs": res["delivered_messages_stats"]["mean"],
                        "dropped_channel_msgs": res["dropped_channel_stats"]["mean"],
                        "dropped_queue_msgs": res["dropped_queue_stats"]["mean"],
                        "expired_msgs": res["expired_messages_stats"]["mean"],
                        "in_queue_msgs": res["in_queue_messages_stats"]["mean"],
                        "bw_deferred_events": res["bandwidth_deferred_stats"]["mean"],
                        "attempted_bytes": res["attempted_bytes_stats"]["mean"],
                        "pdr": res["pdr_stats"]["mean"],
                        "mean_latency_ms": res["latency_ms_stats"]["mean"],
                        "mean_aoi_ms": res["aoi_ms_stats"]["mean"],
                        "comm_rate": res["comm_rate_stats"]["mean"],
                        "pred_error": res["prediction_error_stats"]["mean"],
                    }
                )

    (out_dir / "evaluation_results.json").write_text(json.dumps(all_rows, indent=2))
    if all_rows:
        with (out_dir / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    print(f"Saved evaluation results to {out_dir}")


if __name__ == "__main__":
    main()
