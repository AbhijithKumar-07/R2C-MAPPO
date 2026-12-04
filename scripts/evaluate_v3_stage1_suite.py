"""
Stage 1 Stress, 16-Cell Generalization, and Statistical Validation Suite
for R2C-MAPPO v3 (E7b_gru_stability) vs E0_orig_r2c_v2, E3, and E5.
Evaluates both deterministic=True and deterministic=False separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from backend.app.communication.link_model import ChannelConfig
from backend.app.envs.layout_generator import TEST_LAYOUT_SEEDS
from backend.app.envs.warehouse_env import WarehouseConfig, WarehouseRewardConfig
from backend.app.evaluation.suite import evaluate_policy_episodes, mean_std_ci95
from backend.app.rl.r2c.r2c_mappo import R2CMAPPOPolicy

SEEDS = [42, 101, 202]
ABL_ROOT = Path("artifacts/research_suite/v3_ablations")
OUT_DIR = ABL_ROOT / "stage1_validation"


def default_wh(layout: str = "medium", num_agents: int = 4, max_steps: int = 120) -> WarehouseConfig:
    return WarehouseConfig(
        num_agents=num_agents,
        max_agents=8,
        layout_preset=layout,
        seed_pool=TEST_LAYOUT_SEEDS[:200],
        max_steps=max_steps,
    )


def stress_scenarios() -> List[Dict[str, Any]]:
    return [
        {
            "name": "default_ge",
            "channel": ChannelConfig(
                channel_mode="gilbert_elliott",
                ge_p_good_to_bad=0.05,
                ge_p_bad_to_good=0.30,
                ge_drop_good=0.02,
                ge_drop_bad=0.60,
                delay_ms_choices=(0.0, 50.0),
                bandwidth_bytes_per_step=1024,
            ),
        },
        {
            "name": "ideal",
            "channel": ChannelConfig(channel_mode="ideal"),
        },
        {
            "name": "bw_limited_256B",
            "channel": ChannelConfig(channel_mode="ideal", bandwidth_bytes_per_step=256, queue_capacity_packets=16),
        },
        {
            "name": "combined_stress",
            "channel": ChannelConfig(
                channel_mode="combined",
                packet_drop_prob=0.15,
                delay_ms_choices=(50.0, 100.0),
                bandwidth_bytes_per_step=512,
                comm_range=1.2,
            ),
        },
    ]


def summarize(variant: str, ckpt_kind: str, scenario: str, det: bool, per_seed: List[Dict[str, Any]], wall: float) -> Dict[str, Any]:
    rets = [x["mean_return"] for x in per_seed]
    ords = [x["mean_completed_orders"] for x in per_seed]
    colls = [x["mean_collisions"] for x in per_seed]
    msgs = [x["mean_attempted_messages"] for x in per_seed]
    pdrs = [x["pdr_stats"]["mean"] for x in per_seed if x["pdr_stats"]["mean"] is not None]
    aois = [x["aoi_ms_stats"]["mean"] for x in per_seed]
    stales = [x["stale_uses_stats"]["mean"] for x in per_seed]
    rs = mean_std_ci95(rets)
    os_ = mean_std_ci95(ords)
    cs = mean_std_ci95(colls)
    return {
        "variant": variant,
        "checkpoint": ckpt_kind,
        "scenario": scenario,
        "deterministic": det,
        "seeds": len(per_seed),
        "return_mean": round(rs["mean"], 4),
        "return_std": round(rs["std"], 4),
        "return_ci95": round(rs["ci95"], 4),
        "per_seed_returns": [round(float(r), 4) for r in rets],
        "orders_mean": round(os_["mean"], 4),
        "orders_std": round(os_["std"], 4),
        "collisions_mean": round(cs["mean"], 4),
        "collisions_std": round(cs["std"], 4),
        "msgs_mean": round(float(np.mean(msgs)), 4),
        "pdr_mean": round(float(np.mean(pdrs)), 4) if pdrs else None,
        "aoi_ms": round(float(np.mean(aois)), 4),
        "stale_uses": round(float(np.mean(stales)), 4),
        "eval_wall_s": round(wall, 2),
    }


def eval_variant(
    variant: str,
    ckpt_kind: str,
    wh: WarehouseConfig,
    ch: ChannelConfig,
    num_episodes: int,
    det: bool,
    eval_threshold: float | None = None,
    root_dir: Path = ABL_ROOT,
) -> List[Dict[str, Any]]:
    rw = WarehouseRewardConfig()
    out = []
    for s in SEEDS:
        ckpt = root_dir / variant / f"seed_{s}" / "checkpoints" / f"{ckpt_kind}.pt"
        policy = R2CMAPPOPolicy.load_checkpoint(ckpt, device=torch.device("cpu"))
        policy.set_eval_mode()
        if eval_threshold is not None:
            policy.event_trigger.eval_threshold = float(eval_threshold)
        ep_seeds = [int(TEST_LAYOUT_SEEDS[(s * 17 + i) % len(TEST_LAYOUT_SEEDS)]) for i in range(num_episodes)]
        res = evaluate_policy_episodes(
            policy=policy,
            warehouse_config=wh,
            reward_config=rw,
            channel_config=ch,
            seeds=ep_seeds,
            deterministic=det,
        )
        out.append(res)
    return out


def paired_stats(a_vals: List[float], b_vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    t_stat, t_p = stats.ttest_rel(a, b) if sd_diff > 1e-12 else (0.0, 1.0)
    cohens_d = float(mean_diff / (sd_diff + 1e-12))
    return {
        "n": int(len(diff)),
        "mean_v3": round(float(np.mean(a)), 4),
        "mean_v2": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_diff, 4),
        "std_diff": round(sd_diff, 4),
        "paired_t": round(float(t_stat), 4),
        "p_value": round(float(t_p), 6),
        "cohens_d": round(cohens_d, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["stress", "gen", "stats", "v31_all", "stress_100k", "gen_100k", "bench_250k"], required=True)
    p.add_argument("--eval-threshold", type=float, default=None)
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stress_csv = OUT_DIR / "stage1_stress_comparison.csv"
    gen_csv = OUT_DIR / "stage1_generalization_16cell.csv"

    if args.mode == "stress":
        stress_rows: List[Dict[str, Any]] = []
        stress_variants = [
            ("E0_orig_r2c_v2", ["best_val", "final"]),
            ("E3_raw_reencode_cache", ["best_val"]),
            ("E5_routing_min_k1", ["best_val"]),
            ("E7b_gru_stability", ["best_val", "final"]),
        ]
        wh_med = default_wh("medium", 4, 120)
        for var, ckpts in stress_variants:
            for ck in ckpts:
                for sc in stress_scenarios():
                    for det in [True, False]:
                        t0 = time.perf_counter()
                        res = eval_variant(var, ck, wh_med, sc["channel"], num_episodes=6, det=det)
                        row = summarize(var, ck, sc["name"], det, res, time.perf_counter() - t0)
                        stress_rows.append(row)
                        d_lbl = "DET" if det else "STO"
                        print(
                            f"[STRESS-{d_lbl}] {var:22s} [{ck:8s}] {sc['name']:15s} | "
                            f"ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} ord={row['orders_mean']:4.2f} "
                            f"coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f} aoi={row['aoi_ms']:5.1f}",
                            flush=True,
                        )
        with open(stress_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stress_rows[0].keys()))
            w.writeheader()
            w.writerows(stress_rows)
        print("Saved stress CSV ->", stress_csv)
        return

    if args.mode == "gen":
        gen_rows: List[Dict[str, Any]] = []
        ge_ch = stress_scenarios()[0]["channel"]
        for var in ["E0_orig_r2c_v2", "E7b_gru_stability"]:
            for preset in ["small", "medium", "large", "bottleneck"]:
                for n_ag in [2, 4, 6, 8]:
                    wh_g = default_wh(preset, n_ag, 120)
                    cell = f"{preset}_N{n_ag}"
                    for det in [True, False]:
                        t0 = time.perf_counter()
                        res = eval_variant(var, "best_val", wh_g, ge_ch, num_episodes=4, det=det)
                        row = summarize(var, "best_val", cell, det, res, time.perf_counter() - t0)
                        row["preset"] = preset
                        row["num_agents"] = n_ag
                        gen_rows.append(row)
                        d_lbl = "DET" if det else "STO"
                        print(
                            f"[GEN-{d_lbl}] {var:22s} {cell:14s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                            f"ord={row['orders_mean']:5.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f}",
                            flush=True,
                        )
        with open(gen_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(gen_rows[0].keys()))
            w.writeheader()
            w.writerows(gen_rows)
        print("Saved 16-cell gen CSV ->", gen_csv)
        return

    if args.mode == "stats":
        with open(stress_csv, newline="") as f:
            s_rows = list(csv.DictReader(f))
        with open(gen_csv, newline="") as f:
            g_rows = list(csv.DictReader(f))
        stat_summary: Dict[str, Any] = {}
        for det_str in ["True", "False"]:
            d_key = "DET" if det_str == "True" else "STO"
            v3_sc, v2_sc = [], []
            for sc in stress_scenarios():
                r3 = next(r for r in s_rows if r["variant"] == "E7b_gru_stability" and r["checkpoint"] == "best_val" and r["scenario"] == sc["name"] and r["deterministic"] == det_str)
                r2 = next(r for r in s_rows if r["variant"] == "E0_orig_r2c_v2" and r["checkpoint"] == "best_val" and r["scenario"] == sc["name"] and r["deterministic"] == det_str)
                v3_sc.extend(json.loads(r3["per_seed_returns"]))
                v2_sc.extend(json.loads(r2["per_seed_returns"]))
            v3_cell = [float(g["return_mean"]) for g in g_rows if g["deterministic"] == det_str and g["variant"] == "E7b_gru_stability"]
            v2_cell = [float(g["return_mean"]) for g in g_rows if g["deterministic"] == det_str and g["variant"] == "E0_orig_r2c_v2"]
            stat_summary[d_key] = {
                "stress_seed_scenario_paired": paired_stats(v3_sc, v2_sc),
                "gen_16cell_paired": paired_stats(v3_cell, v2_cell),
            }
        (OUT_DIR / "stage1_stats.json").write_text(json.dumps(stat_summary, indent=2))
        print("Saved stats JSON ->", OUT_DIR / "stage1_stats.json")
        return

    if args.mode == "v31_all":
        rows_all: List[Dict[str, Any]] = []
        wh_med = default_wh("medium", 4, 120)
        var = "E10f_v3_ctde_stdclip_t030"
        th = args.eval_threshold if args.eval_threshold is not None else 0.24
        for sc in stress_scenarios():
            for det in [True, False]:
                t0 = time.perf_counter()
                res = eval_variant(var, "best_val", wh_med, sc["channel"], num_episodes=6, det=det, eval_threshold=th)
                row = summarize(var, "best_val", sc["name"], det, res, time.perf_counter() - t0)
                rows_all.append(row)
                d_lbl = "DET" if det else "STO"
                print(
                    f"[V31-STRESS-{d_lbl}] {sc['name']:15s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                    f"ord={row['orders_mean']:4.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f}",
                    flush=True,
                )
        ge_ch = stress_scenarios()[0]["channel"]
        for preset in ["small", "medium", "large", "bottleneck"]:
            for n_ag in [2, 4, 6, 8]:
                wh_g = default_wh(preset, n_ag, 120)
                cell = f"{preset}_N{n_ag}"
                for det in [True, False]:
                    t0 = time.perf_counter()
                    res = eval_variant(var, "best_val", wh_g, ge_ch, num_episodes=4, det=det, eval_threshold=th)
                    row = summarize(var, "best_val", cell, det, res, time.perf_counter() - t0)
                    rows_all.append(row)
                    d_lbl = "DET" if det else "STO"
                    print(
                        f"[V31-GEN-{d_lbl}] {cell:14s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                        f"ord={row['orders_mean']:4.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f}",
                        flush=True,
                    )
        v31_csv = OUT_DIR / "stage1_v31_e10f_stress_and_gen.csv"
        with open(v31_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
            w.writeheader()
            w.writerows(rows_all)
        print("Saved v3.1 CSV ->", v31_csv)
        return

    root_100k = ABL_ROOT / "budget_100k"
    if args.mode == "stress_100k":
        rows_s: List[Dict[str, Any]] = []
        wh_med = default_wh("medium", 4, 120)
        targets = [
            ("E7b_gru_stability", "final", 0.24, "v3_E7b_t024"),
            ("E7b_gru_stability", "final", 0.50, "v3_E7b_t050"),
            ("E10f_v31_t024", "best_val", 0.24, "v31_E10f_t024"),
        ]
        for var, ck, th, lbl in targets:
            for sc in stress_scenarios():
                for det in [True, False]:
                    t0 = time.perf_counter()
                    res = eval_variant(var, ck, wh_med, sc["channel"], num_episodes=8, det=det, eval_threshold=th, root_dir=root_100k)
                    row = summarize(lbl, ck, sc["name"], det, res, time.perf_counter() - t0)
                    rows_s.append(row)
                    d_lbl = "DET" if det else "STO"
                    print(
                        f"[100K-STRESS-{d_lbl}] {lbl:15s} {sc['name']:15s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                        f"ord={row['orders_mean']:4.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f} aoi={row['aoi_ms']:5.1f}",
                        flush=True,
                    )
        out_p = OUT_DIR / "budget100k_stress_comparison.csv"
        with open(out_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_s[0].keys()))
            w.writeheader()
            w.writerows(rows_s)
        print("Saved 100k stress CSV ->", out_p)
        return

    if args.mode == "gen_100k":
        rows_g: List[Dict[str, Any]] = []
        ge_ch = stress_scenarios()[0]["channel"]
        for preset in ["small", "medium", "large", "bottleneck"]:
            for n_ag in [2, 4, 6, 8]:
                wh_g = default_wh(preset, n_ag, 120)
                cell = f"{preset}_N{n_ag}"
                for det in [True, False]:
                    t0 = time.perf_counter()
                    res = eval_variant("E7b_gru_stability", "final", wh_g, ge_ch, num_episodes=6, det=det, eval_threshold=0.24, root_dir=root_100k)
                    row = summarize("v3_E7b_t024_100k", "final", cell, det, res, time.perf_counter() - t0)
                    row["preset"] = preset
                    row["num_agents"] = n_ag
                    rows_g.append(row)
                    d_lbl = "DET" if det else "STO"
                    print(
                        f"[100K-GEN-{d_lbl}] {cell:14s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                        f"ord={row['orders_mean']:4.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f}",
                        flush=True,
                    )
        out_g = OUT_DIR / "budget100k_generalization_16cell.csv"
        with open(out_g, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_g[0].keys()))
            w.writeheader()
            w.writerows(rows_g)
        print("Saved 100k 16-cell gen CSV ->", out_g)
        return

    if args.mode == "bench_250k":
        root_250k = ABL_ROOT / "budget_250k"
        rows_b: List[Dict[str, Any]] = []
        wh_med = default_wh("medium", 4, 120)
        for ck in ["best_val", "final"]:
            for sc in stress_scenarios():
                for det in [True, False]:
                    t0 = time.perf_counter()
                    res = eval_variant("E10f_v31_t024", ck, wh_med, sc["channel"], num_episodes=8, det=det, eval_threshold=0.24, root_dir=root_250k)
                    row = summarize("v31_E10f_250k", ck, sc["name"], det, res, time.perf_counter() - t0)
                    rows_b.append(row)
                    d_lbl = "DET" if det else "STO"
                    print(
                        f"[250K-STRESS-{d_lbl}] [{ck:8s}] {sc['name']:15s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                        f"ord={row['orders_mean']:4.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f} aoi={row['aoi_ms']:5.1f}",
                        flush=True,
                    )
        ge_ch = stress_scenarios()[0]["channel"]
        for preset in ["small", "medium", "large", "bottleneck"]:
            for n_ag in [2, 4, 6, 8]:
                wh_g = default_wh(preset, n_ag, 120)
                cell = f"{preset}_N{n_ag}"
                for det in [True, False]:
                    t0 = time.perf_counter()
                    res = eval_variant("E10f_v31_t024", "final", wh_g, ge_ch, num_episodes=6, det=det, eval_threshold=0.24, root_dir=root_250k)
                    row = summarize("v31_E10f_250k", "final", cell, det, res, time.perf_counter() - t0)
                    rows_b.append(row)
                    d_lbl = "DET" if det else "STO"
                    print(
                        f"[250K-GEN-{d_lbl}] {cell:14s} | ret={row['return_mean']:5.2f}+-{row['return_ci95']:4.2f} "
                        f"ord={row['orders_mean']:4.2f} coll={row['collisions_mean']:5.1f} msgs={row['msgs_mean']:5.1f}",
                        flush=True,
                    )
        out_250 = OUT_DIR / "budget250k_v31_stress_and_gen.csv"
        with open(out_250, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys()))
            w.writeheader()
            w.writerows(rows_b)
        print("Saved 250k benchmark CSV ->", out_250)


if __name__ == "__main__":
    main()
