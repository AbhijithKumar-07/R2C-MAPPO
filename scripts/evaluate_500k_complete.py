"""
Complete 500K Multi-Seed Benchmark, Robustness & 16-Cell Generalization Suite.
Evaluates Heuristic-A*, all 7 completed 500K baselines (runs_500k/),
and R2C-MAPPO v3.1 (E10f @ th=0.65) + R2C-MAPPO v3.2 Sparse (E10g @ th=0.60)
on identical test seeds, channel scenarios, and 16-cell layout/fleet generalization grid.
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
from scripts.evaluate_campaign import compute_paired_stats, extract_eval_row, write_csv


def default_ge_channel() -> ChannelConfig:
    return ChannelConfig(
        channel_mode="gilbert_elliott",
        ge_p_good_to_bad=0.05,
        ge_p_bad_to_good=0.30,
        ge_drop_good=0.02,
        ge_drop_bad=0.60,
        delay_ms_choices=(0.0, 50.0),
        step_duration_ms=50.0,
        bandwidth_bytes_per_step=1024,
    )


def build_model_specs(checkpoint_kind: str) -> List[Tuple[str, str, Path, Optional[float], bool]]:
    """Return (label, key, base_dir, eval_threshold_override, has_comm) for all 500K models."""
    specs: List[Tuple[str, str, Path, Optional[float], bool]] = [
        ("IPPO", "ippo", Path("artifacts/research_suite/runs_500k/ippo"), None, False),
        ("MAPPO (No Comm)", "mappo", Path("artifacts/research_suite/runs_500k/mappo"), None, False),
        ("Dense MAPPO", "dense_mappo", Path("artifacts/research_suite/runs_500k/dense_mappo"), None, True),
        ("IC3Net-Style MAPPO", "ic3net_mappo", Path("artifacts/research_suite/runs_500k/ic3net_mappo"), None, True),
        ("TarMAC-Style MAPPO", "tarmac_mappo", Path("artifacts/research_suite/runs_500k/tarmac_mappo"), None, True),
        ("TGN-APC-Style MAPPO", "tgn_apc_mappo", Path("artifacts/research_suite/runs_500k/tgn_apc_mappo"), None, True),
        ("MA-DyRoLT-Style MAPPO", "ma_dyrolt_mappo", Path("artifacts/research_suite/runs_500k/ma_dyrolt_mappo"), None, True),
        (
            "R2C-MAPPO v3.1 (Ours, th=0.65)",
            "r2c_mappo",
            Path("artifacts/research_suite/v3_ablations/budget_500k/E10f_v31_t024"),
            0.65,
            True,
        ),
        (
            "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)",
            "r2c_mappo_v3_2",
            Path("artifacts/research_suite/v3_ablations/budget_500k/E10g_v32_sparse"),
            0.60,
            True,
        ),
    ]
    for _, key, base_dir, _, _ in specs:
        for s in (42, 101, 202):
            ck = base_dir / f"seed_{s}" / "checkpoints" / f"{checkpoint_kind}.pt"
            if not ck.exists():
                raise FileNotFoundError(f"Missing 500K checkpoint for {key} seed={s}: {ck}")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate complete 500K models vs R2C-MAPPO v3.1/v3.2.")
    parser.add_argument("--output-dir", type=str, default="artifacts/research_suite/evaluation_500k_v3")
    parser.add_argument("--checkpoint-kind", type=str, default="final", choices=["best_val", "final", "latest"])
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--gen-episodes", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=120)
    args = parser.parse_args()

    seeds = [42, 101, 202]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_seeds = TEST_LAYOUT_SEEDS[: args.eval_episodes]
    gen_seeds = TEST_LAYOUT_SEEDS[: args.gen_episodes]
    rw_cfg = WarehouseRewardConfig()
    train_channel = default_ge_channel()
    test_wh = WarehouseConfig(
        num_agents=4, max_agents=8, layout_preset="medium",
        seed_pool=TEST_LAYOUT_SEEDS[:200], max_steps=args.max_steps,
    )
    scenarios = [{"name": "default_ge", "channel": train_channel}] + build_robustness_suite()
    specs = build_model_specs(args.checkpoint_kind)

    comp_rows: List[Dict[str, Any]] = []
    per_seed_returns: Dict[str, Dict[str, List[float]]] = {}
    per_seed_orders: Dict[str, Dict[str, List[float]]] = {}
    per_seed_collisions: Dict[str, Dict[str, List[float]]] = {}

    t0 = time.time()
    ev_h = evaluate_policy_episodes(
        None, test_wh, rw_cfg, train_channel, seeds=test_seeds, deterministic=True,
        heuristic=HeuristicAStarPlanner("none"),
    )
    h_wall = time.time() - t0
    for sc in scenarios:
        comp_rows.append(
            extract_eval_row(
                "Heuristic-A*", "heuristic_astar", sc["name"], 1,
                [ev_h], [h_wall], args.eval_episodes, args.max_steps,
            )
        )

    for label, alg_key, base_dir, th_override, has_comm in specs:
        per_seed_returns[alg_key] = {}
        per_seed_orders[alg_key] = {}
        per_seed_collisions[alg_key] = {}
        policies: List[Tuple[int, R2CMAPPOPolicy]] = []
        for s in seeds:
            pol = R2CMAPPOPolicy.load_checkpoint(base_dir / f"seed_{s}" / "checkpoints" / f"{args.checkpoint_kind}.pt", load_optimizers=False)
            pol.set_eval_mode()
            if th_override is not None and pol.event_trigger is not None:
                pol.event_trigger.eval_threshold = th_override
            policies.append((s, pol))

        cached_evs_walls: Optional[Tuple[List[Dict[str, Any]], List[float]]] = None
        for sc in scenarios:
            if not has_comm and cached_evs_walls is not None:
                evs, walls = cached_evs_walls
            else:
                evs, walls = [], []
                for _, pol in policies:
                    t_s = time.time()
                    evs.append(evaluate_policy_episodes(pol, test_wh, rw_cfg, sc["channel"], seeds=test_seeds, deterministic=True))
                    walls.append(time.time() - t_s)
                if not has_comm:
                    cached_evs_walls = (evs, walls)
            per_seed_returns[alg_key][sc["name"]] = [e["mean_return"] for e in evs]
            per_seed_orders[alg_key][sc["name"]] = [e["mean_completed_orders"] for e in evs]
            per_seed_collisions[alg_key][sc["name"]] = [e["mean_collisions"] for e in evs]
            row = extract_eval_row(
                label, alg_key, sc["name"], len(policies), evs, walls,
                args.eval_episodes, args.max_steps, seeds,
            )
            comp_rows.append(row)
            pdr_s = f"{row['pdr']:.3f}" if row["pdr"] is not None else "N/A"
            print(
                f"[500K] {label:36s} | {sc['name']:15s} | ret={row['return_mean']:6.2f}±{row['return_ci95']:.2f} "
                f"| ord={row['orders_mean']:4.2f} | coll={row['collisions_mean']:5.1f} | msgs={row['attempted_msgs']:6.1f} | pdr={pdr_s}",
                flush=True,
            )
        del policies

    write_csv(out_dir / f"comparisons_500k_{args.checkpoint_kind}.csv", comp_rows)
    stat_tests = (
        compute_paired_stats(per_seed_returns, "return")
        + compute_paired_stats(per_seed_orders, "orders")
        + compute_paired_stats(per_seed_collisions, "collisions")
    )
    (out_dir / f"statistical_tests_500k_{args.checkpoint_kind}.json").write_text(json.dumps(stat_tests, indent=2))

    gen_rows: List[Dict[str, Any]] = []
    for label, alg_key, base_dir, th_override, _ in specs:
        policies = []
        for s in seeds:
            pol = R2CMAPPOPolicy.load_checkpoint(base_dir / f"seed_{s}" / "checkpoints" / f"{args.checkpoint_kind}.pt", load_optimizers=False)
            pol.set_eval_mode()
            if th_override is not None and pol.event_trigger is not None:
                pol.event_trigger.eval_threshold = th_override
            policies.append((s, pol))
        for preset in ("small", "medium", "large", "bottleneck"):
            for n_ag in (2, 4, 6, 8):
                g_wh = WarehouseConfig(
                    num_agents=n_ag, max_agents=8, layout_preset=preset,
                    seed_pool=TEST_LAYOUT_SEEDS[:200], max_steps=args.max_steps,
                )
                evs, walls = [], []
                for _, pol in policies:
                    t_s = time.time()
                    evs.append(evaluate_policy_episodes(pol, g_wh, rw_cfg, train_channel, seeds=gen_seeds, deterministic=True))
                    walls.append(time.time() - t_s)
                row = extract_eval_row(
                    label, alg_key, f"{preset}_N{n_ag}", len(policies), evs, walls,
                    args.gen_episodes, args.max_steps, seeds,
                )
                row["preset"] = preset
                row["num_agents"] = n_ag
                gen_rows.append(row)
        del policies
        print(f"[500K-GEN] Completed 16 generalization cells for {label}", flush=True)

    write_csv(out_dir / f"generalization_500k_{args.checkpoint_kind}.csv", gen_rows)
    payload = {
        "meta": {
            "stage": "500k",
            "checkpoint_kind": args.checkpoint_kind,
            "seeds": seeds,
            "eval_episodes_per_scenario": args.eval_episodes,
            "gen_episodes_per_cell": args.gen_episodes,
            "max_steps": args.max_steps,
        },
        "comparisons": comp_rows,
        "generalization": gen_rows,
        "statistical_tests": stat_tests,
    }
    (out_dir / f"evaluation_results_500k_{args.checkpoint_kind}.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved complete 500K evaluation results -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
