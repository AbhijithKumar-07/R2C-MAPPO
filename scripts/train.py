"""
CLI Headless Training Entrypoint for R2C-MAPPO and MARL Baselines.
Example:
  python scripts/train.py --algorithm r2c_mappo --seed 42 --steps 50000 --num-envs 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.rl.trainers.r2c_trainer import HeadlessMARLTrainer, TrainRunConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless R2C-MAPPO & Baseline Trainer")
    p.add_argument("--config", type=str, default=None, help="Optional JSON experiment config path")
    p.add_argument("--algorithm", type=str, default="r2c_mappo",
                   choices=["ippo", "mappo", "dense_mappo", "ic3net_mappo", "tarmac_mappo",
                            "tgn_apc_mappo", "ma_dyrolt_mappo", "r2c_mappo"])
    p.add_argument("--experiment-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--num-agents", type=int, default=4)
    p.add_argument("--max-agents", type=int, default=8)
    p.add_argument("--fleet-counts", type=int, nargs="*", default=None, help="e.g. 2 4 6")
    p.add_argument("--layout-preset", type=str, default="medium", choices=["small", "medium", "large", "bottleneck"])
    p.add_argument("--channel-mode", type=str, default="ideal", choices=["ideal", "bernoulli", "gilbert_elliott", "combined"])
    p.add_argument("--drop-prob", type=float, default=0.0)
    p.add_argument("--delay-ms", type=float, nargs="*", default=[0.0])
    p.add_argument("--bandwidth", type=int, default=0)
    p.add_argument("--lambda-msg", type=float, default=0.01)
    p.add_argument("--lambda-byte", type=float, default=0.0001)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--checkpoint-interval", type=int, default=10)
    p.add_argument("--no-gru", action="store_true")
    p.add_argument("--no-risk", action="store_true")
    p.add_argument("--no-trigger", action="store_true")
    p.add_argument("--no-adaptive-k", action="store_true")
    p.add_argument("--no-link-rel", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-aoi", action="store_true")
    p.add_argument("--no-stale-pred", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.config:
        raw = json.loads(Path(args.config).read_text())
        wh = WarehouseConfig(**raw.get("warehouse", {}))
        rw = WarehouseRewardConfig(**raw.get("reward", {}))
        ch_raw = raw.get("channel", {})
        if "delay_ms_choices" in ch_raw:
            ch_raw["delay_ms_choices"] = tuple(ch_raw["delay_ms_choices"])
        ch = ChannelConfig(**ch_raw)
        cfg = TrainRunConfig(
            experiment_name=raw.get("experiment_name", f"{args.algorithm}_s{args.seed}"),
            algorithm=raw.get("algorithm", args.algorithm),
            seed=raw.get("seed", args.seed),
            total_env_steps=raw.get("total_env_steps", args.steps),
            num_envs=raw.get("num_envs", args.num_envs),
            rollout_steps=raw.get("rollout_steps", args.rollout_steps),
            eval_interval_updates=raw.get("eval_interval_updates", 10),
            eval_episodes=raw.get("eval_episodes", 6),
            checkpoint_interval_updates=raw.get("checkpoint_interval_updates", 10),
            output_dir=raw.get("output_dir", f"artifacts/runs/{args.algorithm}_s{args.seed}"),
            warehouse=wh,
            reward=rw,
            channel=ch,
        )
    else:
        exp_name = args.experiment_name or f"{args.algorithm}_s{args.seed}"
        out_dir = args.output_dir or f"artifacts/runs/{exp_name}"
        overrides = {}
        if args.no_gru:
            overrides["use_temporal_gru"] = False
        if args.no_risk:
            overrides["use_risk_estimator"] = False
        if args.no_trigger:
            overrides["use_event_trigger"] = False
        if args.no_adaptive_k:
            overrides["use_adaptive_topk"] = False
        if args.no_link_rel:
            overrides["use_link_reliability"] = False
        if args.no_cache:
            overrides["use_message_cache"] = False
        if args.no_aoi:
            overrides["use_aoi_features"] = False
        if args.no_stale_pred:
            overrides["use_stale_prediction"] = False

        cfg = TrainRunConfig(
            experiment_name=exp_name,
            algorithm=args.algorithm,
            seed=args.seed,
            total_env_steps=args.steps,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            eval_interval_updates=args.eval_interval,
            checkpoint_interval_updates=args.checkpoint_interval,
            output_dir=out_dir,
            resume_from=args.resume_from,
            warehouse=WarehouseConfig(
                num_agents=args.num_agents,
                max_agents=args.max_agents,
                active_robot_counts=args.fleet_counts,
                layout_preset=args.layout_preset,
                max_steps=args.max_steps,
            ),
            reward=WarehouseRewardConfig(
                comm_msg_cost=args.lambda_msg,
                comm_byte_cost=args.lambda_byte,
            ),
            channel=ChannelConfig(
                channel_mode=args.channel_mode,
                packet_drop_prob=args.drop_prob,
                delay_ms_choices=tuple(float(d) for d in args.delay_ms),
                bandwidth_bytes_per_step=args.bandwidth,
            ),
            r2c_overrides=overrides,
        )

    def on_prog(row: dict) -> None:
        val_str = f" | val_ret={row['val_return']:.2f} val_ord={row['val_orders']:.2f}" if "val_return" in row else ""
        pdr_str = f"{row['mean_pdr']:.2f}" if row.get("mean_pdr") is not None else "N/A"
        print(
            f"[{cfg.experiment_name}] upd={row['update']:03d} steps={row['env_steps']:7d} "
            f"ret={row['mean_return']:6.2f} ord={row['mean_orders']:.2f} coll={row['mean_collisions']:.2f} "
            f"msgs={row['mean_attempted_msgs']:.1f} pdr={pdr_str}{val_str}"
        )

    trainer = HeadlessMARLTrainer(cfg, device=args.device, progress_callback=on_prog)
    res = trainer.train()
    print(f"Training completed in {res['wall_time_s']}s | best_val_return={res['best_val_return']:.3f}")
    print(f"Best checkpoint: {res['best_checkpoint']}")


if __name__ == "__main__":
    main()
