"""
Ablation Ladder (A0..A8) & Component-Removal Runner for R2C-MAPPO.
Trains and evaluates each ablation variant across multiple seeds under identical
warehouse and stochastic channel settings, exporting mean ± std & 95% CI.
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
from backend.app.evaluation.suite import evaluate_policy_episodes, mean_std_ci95, optional_mean_std_ci95
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy
from backend.app.rl.trainers.r2c_trainer import HeadlessMARLTrainer, TrainRunConfig


ABLATION_LADDER: Dict[str, Dict[str, Any]] = {
    "A0_mappo_no_comm": {"algorithm": "mappo", "overrides": {}},
    "A1_dense_mappo": {"algorithm": "dense_mappo", "overrides": {}},
    "A2_event_trigger": {
        "algorithm": "r2c_mappo",
        "overrides": {
            "use_temporal_gru": False, "use_risk_estimator": False, "use_event_trigger": True,
            "use_adaptive_topk": False, "broadcast_mode": True, "use_link_reliability": False,
            "use_message_cache": False, "use_aoi_features": False, "use_stale_prediction": False,
        },
    },
    "A3_plus_risk_temporal": {
        "algorithm": "r2c_mappo",
        "overrides": {
            "use_temporal_gru": True, "use_risk_estimator": True, "use_event_trigger": True,
            "use_adaptive_topk": False, "broadcast_mode": True, "use_link_reliability": False,
            "use_message_cache": False, "use_aoi_features": False, "use_stale_prediction": False,
        },
    },
    "A4_plus_adaptive_topk": {
        "algorithm": "r2c_mappo",
        "overrides": {
            "use_temporal_gru": True, "use_risk_estimator": True, "use_event_trigger": True,
            "use_adaptive_topk": True, "use_link_reliability": True,
            "use_message_cache": False, "use_aoi_features": False, "use_stale_prediction": False,
        },
    },
    "A5_plus_cache_only": {
        "algorithm": "r2c_mappo",
        "overrides": {
            "use_temporal_gru": True, "use_risk_estimator": True, "use_event_trigger": True,
            "use_adaptive_topk": True, "use_link_reliability": True,
            "use_message_cache": True, "use_aoi_features": False, "use_stale_prediction": False,
        },
    },
    "A6_full_r2c_mappo": {"algorithm": "r2c_mappo", "overrides": {}},
    "R1_no_risk": {"algorithm": "r2c_mappo", "overrides": {"use_risk_estimator": False}},
    "R2_fixed_top1": {"algorithm": "r2c_mappo", "overrides": {"use_adaptive_topk": False, "fixed_k": 1}},
    "R3_no_link_rel": {"algorithm": "r2c_mappo", "overrides": {"use_link_reliability": False}},
    "R4_no_aoi_pred": {"algorithm": "r2c_mappo", "overrides": {"use_aoi_features": False, "use_stale_prediction": False}},
}


def main() -> None:
    p = argparse.ArgumentParser(description="Run R2C-MAPPO Ablation Suite")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--eval-interval", type=int, default=8)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--variants", nargs="*", default=["A0_mappo_no_comm", "A1_dense_mappo", "A4_plus_adaptive_topk", "A6_full_r2c_mappo"])
    p.add_argument("--output-dir", type=str, default="artifacts/ablation")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--no-export", action="store_true", help="Skip overwriting summary files during sharded runs")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_seeds = TEST_LAYOUT_SEEDS[: args.eval_episodes]
    channel_cfg = ChannelConfig(
        channel_mode="gilbert_elliott",
        ge_p_good_to_bad=0.06,
        ge_p_bad_to_good=0.25,
        ge_drop_good=0.02,
        ge_drop_bad=0.60,
        delay_ms_choices=(0.0, 50.0, 100.0),
    )
    wh_cfg = WarehouseConfig(num_agents=4, max_agents=8, max_steps=120, layout_preset="medium")
    rw_cfg = WarehouseRewardConfig()

    summary_rows: List[Dict[str, Any]] = []
    for var_name in args.variants:
        spec = ABLATION_LADDER[var_name]
        returns, orders, colls, msgs, pdrs, aois = [], [], [], [], [], []
        for seed in args.seeds:
            run_dir = out_dir / var_name / f"seed_{seed}"
            ckpt_file = run_dir / "checkpoints" / "best_val.pt"
            hist_file = run_dir / "train_history.json"
            if args.skip_existing and ckpt_file.exists() and hist_file.exists():
                hist_loaded = json.loads(hist_file.read_text())
                if hist_loaded and hist_loaded[-1].get("env_steps", 0) >= args.steps:
                    pol = R2CMAPPOPolicy.load_checkpoint(ckpt_file, load_optimizers=False)
                else:
                    pol = None
            else:
                pol = None

            if pol is None:
                rcfg = TrainRunConfig(
                    experiment_name=f"{var_name}_s{seed}",
                    algorithm=spec["algorithm"],
                    seed=seed,
                    total_env_steps=args.steps,
                    num_envs=args.num_envs,
                    rollout_steps=args.rollout_steps,
                    eval_interval_updates=args.eval_interval,
                    eval_episodes=4,
                    output_dir=str(run_dir),
                    warehouse=wh_cfg,
                    reward=rw_cfg,
                    channel=channel_cfg,
                    r2c_overrides=dict(spec["overrides"]),
                )
                trainer = HeadlessMARLTrainer(rcfg, device=args.device)
                tr = trainer.train()
                pol = R2CMAPPOPolicy.load_checkpoint(Path(tr["best_checkpoint"]), load_optimizers=False)
            ev = evaluate_policy_episodes(
                policy=pol,
                warehouse_config=WarehouseConfig(num_agents=4, max_agents=8, max_steps=120, seed_pool=TEST_LAYOUT_SEEDS[:200]),
                reward_config=rw_cfg,
                channel_config=channel_cfg,
                seeds=test_seeds,
                deterministic=True,
            )
            returns.append(ev["mean_return"])
            orders.append(ev["mean_completed_orders"])
            colls.append(ev["mean_collisions"])
            msgs.append(ev["mean_attempted_messages"])
            pdrs.append(ev["pdr_stats"]["mean"])
            aois.append(ev["aoi_ms_stats"]["mean"])

        r_st = mean_std_ci95(returns)
        o_st = mean_std_ci95(orders)
        c_st = mean_std_ci95(colls)
        m_st = mean_std_ci95(msgs)
        p_st = optional_mean_std_ci95(pdrs)
        row = {
            "variant": var_name,
            "seeds": len(args.seeds),
            "steps_per_seed": args.steps,
            "return_mean": r_st["mean"], "return_std": r_st["std"], "return_ci95": r_st["ci95"],
            "orders_mean": o_st["mean"], "orders_std": o_st["std"],
            "collisions_mean": c_st["mean"], "collisions_std": c_st["std"],
            "msgs_mean": m_st["mean"], "msgs_std": m_st["std"],
            "pdr_mean": p_st["mean"],
            "aoi_ms_mean": mean_std_ci95(aois)["mean"],
        }
        summary_rows.append(row)
        print(f"{var_name:24s} | ret={row['return_mean']:.2f}±{row['return_std']:.2f} | ord={row['orders_mean']:.2f} | msgs={row['msgs_mean']:.1f}")

    if not args.no_export:
        (out_dir / "ablation_results.json").write_text(json.dumps(summary_rows, indent=2))
        if summary_rows:
            with (out_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
