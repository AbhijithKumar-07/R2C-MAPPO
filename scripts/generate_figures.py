"""
Generate Publication-Grade Figures (300 DPI PNG + PDF) directly from verified 500K
and multi-budget CSV/JSON artifacts in `artifacts/research_suite/`.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "research_suite" / "figures"

# Clean academic/industrial daylight palette
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cbd5e1",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def short_label(name: str) -> str:
    mapping = {
        "R2C-MAPPO v3.1 (Ours, th=0.65)": "R2C-MAPPO v3.1 (Ours)",
        "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)": "R2C-MAPPO v3.2 Sparse",
        "TarMAC-Style MAPPO": "TarMAC-MAPPO",
        "Dense MAPPO": "Dense MAPPO",
        "IC3Net-Style MAPPO": "IC3Net-MAPPO",
        "MA-DyRoLT-Style MAPPO": "MA-DyRoLT",
        "TGN-APC-Style MAPPO": "TGN-APC",
        "MAPPO (No Comm)": "MAPPO (No Comm)",
        "IPPO": "IPPO (No Comm)",
        "Heuristic-A*": "Heuristic-A*",
    }
    return mapping.get(name, name)


def fig1_pareto_return_vs_messages() -> None:
    rows = load_csv(ROOT / "artifacts" / "research_suite" / "evaluation_500k_v3" / "comparisons_500k_final.csv")
    agg: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        m = r["model"]
        agg[m]["ret"].append(float(r["return_mean"]))
        agg[m]["msgs"].append(float(r["attempted_msgs"]))
        agg[m]["ord"].append(float(r["orders_mean"]))

    colors = {
        "R2C-MAPPO v3.1 (Ours, th=0.65)": "#1d4ed8",
        "R2C-MAPPO v3.2 Sparse (Ours, th=0.60)": "#0284c7",
        "IPPO": "#059669",
        "MAPPO (No Comm)": "#10b981",
        "TarMAC-Style MAPPO": "#d97706",
        "Dense MAPPO": "#dc2626",
        "IC3Net-Style MAPPO": "#7c3aed",
        "MA-DyRoLT-Style MAPPO": "#db2777",
        "TGN-APC-Style MAPPO": "#64748b",
        "Heuristic-A*": "#475569",
    }

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for model, vals in agg.items():
        x = float(np.mean(vals["msgs"])) + 1.0  # +1 for log(1 + msgs) clarity
        y = float(np.mean(vals["ret"]))
        is_r2c = "R2C-MAPPO" in model
        marker = "*" if "v3.1" in model else ("D" if "v3.2" in model else ("s" if np.mean(vals["msgs"]) == 0 else "o"))
        size = 240 if "v3.1" in model else (110 if "v3.2" in model else 80)
        ax.scatter(
            x, y,
            s=size,
            color=colors.get(model, "#334155"),
            marker=marker,
            edgecolors="#0f172a" if is_r2c else "white",
            linewidths=1.0,
            zorder=5 if is_r2c else 3,
        )
        dx, dy = (1.12, 0.7)
        if "IPPO" in model:
            dx, dy = (1.16, -0.3)
        elif "MAPPO (No Comm)" in model:
            dx, dy = (1.16, -0.5)
        elif "Heuristic" in model:
            dx, dy = (1.16, -0.4)
        elif "Dense" in model:
            dx, dy = (0.42, 1.3)
        elif "TGN" in model:
            dx, dy = (0.42, 1.2)
        elif "TarMAC" in model:
            dx, dy = (0.58, 1.5)
        elif "IC3Net" in model:
            dx, dy = (0.48, 1.3)
        elif "MA-DyRoLT" in model:
            dx, dy = (1.16, -1.6)
        elif "v3.2" in model:
            dx, dy = (0.28, -3.9)
        elif "v3.1" in model:
            dx, dy = (1.18, 1.4)
        ax.annotate(
            f"{short_label(model)}\n({np.mean(vals['msgs']):.1f} msgs, {y:.2f})",
            xy=(x, y),
            xytext=(x * dx, y + dy),
            fontsize=8.2,
            fontweight="bold" if is_r2c else "normal",
            color="#0f172a" if is_r2c else "#334155",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8) if is_r2c else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.8, 3200)
    ax.set_ylim(23, 58)
    ax.set_xlabel("Attempted Messages per Episode (+1, log scale)")
    ax.set_ylabel("Mean Episode Return across 12 Network Regimes")
    ax.set_title("500K Communication-Efficiency Pareto Frontier (12-Scenario Mean, 3 Seeds)")
    ax.grid(True, which="both", alpha=0.65)
    for d in (OUT_DIR, ROOT / "paper" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig1_pareto_return_vs_messages.png")
        fig.savefig(d / "fig1_pareto_return_vs_messages.pdf")
    plt.close(fig)


def fig2_training_progression_curves() -> None:
    series_specs = [
        ("R2C-MAPPO v3.1 (E10f)", ROOT / "artifacts/research_suite/v3_ablations/budget_500k/E10f_v31_t024", "#1d4ed8", "-"),
        ("R2C-MAPPO v3.2 Sparse (E10g)", ROOT / "artifacts/research_suite/v3_ablations/budget_500k/E10g_v32_sparse", "#0284c7", "--"),
        ("IPPO (No Comm)", ROOT / "artifacts/research_suite/runs_500k/ippo", "#059669", "-"),
        ("TarMAC-MAPPO", ROOT / "artifacts/research_suite/runs_500k/tarmac_mappo", "#d97706", "-."),
        ("MAPPO (No Comm)", ROOT / "artifacts/research_suite/runs_500k/mappo", "#10b981", ":"),
        ("Dense MAPPO", ROOT / "artifacts/research_suite/runs_500k/dense_mappo", "#dc2626", ":"),
        ("MA-DyRoLT", ROOT / "artifacts/research_suite/runs_500k/ma_dyrolt_mappo", "#db2777", "-."),
        ("R2C-MAPPO v2 (Paused s42)", ROOT / "artifacts/research_suite/runs_500k/r2c_mappo", "#64748b", "--"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for label, root_dir, col, ls in series_specs:
        seeds = [42] if "Paused" in label else [42, 101, 202]
        curves_val: Dict[int, List[float]] = defaultdict(list)
        curves_ev: Dict[int, List[float]] = defaultdict(list)
        for s in seeds:
            hf = root_dir / f"seed_{s}" / "train_history.json"
            if not hf.exists():
                continue
            hist = json.loads(hf.read_text(encoding="utf-8"))
            for row in hist:
                st = int(row["env_steps"])
                if "val_return" in row and row["val_return"] is not None:
                    curves_val[st].append(float(row["val_return"]))
                if "explained_variance" in row and row["explained_variance"] is not None:
                    curves_ev[st].append(float(row["explained_variance"]))

        if curves_val:
            xs = sorted(curves_val.keys())
            means = np.array([np.mean(curves_val[x]) for x in xs])
            stds = np.array([np.std(curves_val[x]) for x in xs])
            x_k = np.array(xs) / 1000.0
            lw = 2.4 if "R2C-MAPPO v3" in label else 1.5
            ax1.plot(x_k, means, label=label, color=col, linestyle=ls, linewidth=lw)
            if len(seeds) > 1 and "R2C-MAPPO v3.1" in label:
                ax1.fill_between(x_k, means - stds, means + stds, color=col, alpha=0.12)

        if curves_ev and any(k in label for k in ("R2C-MAPPO", "TarMAC", "MAPPO (No Comm)", "Dense")):
            xs = sorted(curves_ev.keys())
            # Smooth rolling window over updates for clean curve
            evs = np.array([np.mean(curves_ev[x]) for x in xs])
            if len(evs) >= 7:
                evs = np.convolve(evs, np.ones(7) / 7, mode="valid")
                xs = xs[6:]
            ax2.plot(np.array(xs) / 1000.0, evs, label=label, color=col, linestyle=ls, linewidth=2.0 if "R2C-MAPPO v3" in label else 1.4)

    ax1.set_title("Validation Return Progression (0 -> 500K Steps)")
    ax1.set_xlabel("Environment Steps (thousands)")
    ax1.set_ylabel("Validation Return")
    ax1.grid(True, alpha=0.6)
    ax1.legend(fontsize=7.8, loc="lower right")

    ax2.set_title("Critic Explained Variance (Smoothed)")
    ax2.set_xlabel("Environment Steps (thousands)")
    ax2.set_ylabel("Explained Variance (EV)")
    ax2.set_ylim(-0.05, 0.85)
    ax2.grid(True, alpha=0.6)
    ax2.legend(fontsize=7.8, loc="lower right")

    fig.tight_layout()
    for d in (OUT_DIR, ROOT / "paper" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig2_training_progression_curves.png")
        fig.savefig(d / "fig2_training_progression_curves.pdf")
    plt.close(fig)


def fig3_bottleneck_fleet_scalability() -> None:
    rows = load_csv(ROOT / "artifacts" / "research_suite" / "evaluation_500k_v3" / "generalization_500k_final.csv")
    bn = [r for r in rows if r["preset"] == "bottleneck"]
    models = [
        ("R2C-MAPPO v3.1 (Ours, th=0.65)", "#1d4ed8", "-", "o"),
        ("R2C-MAPPO v3.2 Sparse (Ours, th=0.60)", "#0284c7", "--", "D"),
        ("IPPO", "#059669", "-", "s"),
        ("TarMAC-Style MAPPO", "#d97706", "-.", "^"),
        ("MAPPO (No Comm)", "#10b981", ":", "v"),
        ("Dense MAPPO", "#dc2626", ":", "x"),
    ]
    fleet = [2, 4, 6, 8]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for m, col, ls, mk in models:
        sub = {int(r["num_agents"]): r for r in bn if r["model"] == m}
        rets = [float(sub[n]["return_mean"]) for n in fleet]
        msgs = [float(sub[n]["attempted_msgs"]) for n in fleet]
        ax1.plot(fleet, rets, label=short_label(m), color=col, linestyle=ls, marker=mk, linewidth=2.3 if "v3.1" in m else 1.6)
        ax2.plot(fleet, [max(v, 0.1) for v in msgs], label=short_label(m), color=col, linestyle=ls, marker=mk, linewidth=2.3 if "v3.1" in m else 1.6)

    ax1.set_title("Unseen Bottleneck Topology Return vs. Fleet Size")
    ax1.set_xlabel("Active AMR Fleet Size (N)")
    ax1.set_ylabel("Mean Episode Return")
    ax1.set_xticks(fleet)
    ax1.grid(True, alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.set_yscale("log")
    ax2.set_title("Attempted Messages vs. Fleet Size (Log Scale)")
    ax2.set_xlabel("Active AMR Fleet Size (N)")
    ax2.set_ylabel("Attempted Msgs / Episode")
    ax2.set_xticks(fleet)
    ax2.grid(True, which="both", alpha=0.6)

    fig.tight_layout()
    for d in (OUT_DIR, ROOT / "paper" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig3_bottleneck_fleet_scalability.png")
        fig.savefig(d / "fig3_bottleneck_fleet_scalability.pdf")
    plt.close(fig)


def fig4_bandwidth_and_bottleneck_stress() -> None:
    comp_4 = load_csv(ROOT / "artifacts" / "research_suite" / "evaluation_500k_v3" / "comparisons_500k_final.csv")
    bn_6 = load_csv(ROOT / "artifacts" / "research_suite" / "evaluation_500k_bottleneck" / "bottleneck_stress_final.csv")

    comm_models = [
        ("R2C-MAPPO v3.1 (Ours, th=0.65)", "#1d4ed8"),
        ("R2C-MAPPO v3.2 Sparse (Ours, th=0.60)", "#0284c7"),
        ("TarMAC-Style MAPPO", "#d97706"),
        ("MA-DyRoLT-Style MAPPO", "#db2777"),
        ("IC3Net-Style MAPPO", "#7c3aed"),
        ("Dense MAPPO", "#dc2626"),
        ("TGN-APC-Style MAPPO", "#64748b"),
    ]
    pdr_4 = {(r["model"], r["scenario"]): float(r["pdr"]) * 100.0 for r in comp_4 if r["pdr"] not in ("", "None")}
    pdr_6 = {(r["model"], r["scenario"]): float(r["pdr"]) * 100.0 for r in bn_6 if r["pdr"] not in ("", "None")}
    ret_6 = {(r["model"], r["scenario"]): float(r["return_mean"]) for r in bn_6}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    names = [short_label(m) for m, _ in comm_models]
    y_idx = np.arange(len(comm_models))
    h = 0.26
    ax1.barh(y_idx + h, [pdr_4.get((m, "bw_limited_256B"), 0) for m, _ in comm_models], height=h, label="Medium N=4 (bw_256B)", color="#1d4ed8")
    ax1.barh(y_idx, [pdr_4.get((m, "combined_stress"), 0) for m, _ in comm_models], height=h, label="Medium N=4 (combined_stress)", color="#0ea5e9")
    ax1.barh(y_idx - h, [pdr_6.get((m, "bn_N6_bw_256B"), 0) for m, _ in comm_models], height=h, label="Bottleneck N=6 (bw_256B)", color="#059669")
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Packet Delivery Ratio (PDR %)")
    ax1.set_title("Bandwidth & Stress PDR Resilience (No Queue Collapse)")
    ax1.grid(True, axis="x", alpha=0.6)
    ax1.legend(fontsize=8, loc="lower right")

    bn_all = [
        ("R2C-MAPPO v3.1 (Ours, th=0.65)", "#1d4ed8"),
        ("IPPO", "#059669"),
        ("R2C-MAPPO v3.2 Sparse (Ours, th=0.60)", "#0284c7"),
        ("TarMAC-Style MAPPO", "#d97706"),
        ("MAPPO (No Comm)", "#10b981"),
        ("MA-DyRoLT-Style MAPPO", "#db2777"),
        ("Dense MAPPO", "#dc2626"),
        ("IC3Net-Style MAPPO", "#7c3aed"),
        ("TGN-APC-Style MAPPO", "#64748b"),
    ]
    x = np.arange(len(bn_all))
    w = 0.36
    ax2.bar(x - w / 2, [ret_6.get((m, "bn_N6_default_ge"), 0) for m, _ in bn_all], width=w, label="Bottleneck N=6 (default_ge)", color="#1d4ed8")
    ax2.bar(x + w / 2, [ret_6.get((m, "bn_N6_bw_256B"), 0) for m, _ in bn_all], width=w, label="Bottleneck N=6 (bw_256B)", color="#059669")
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_label(m) for m, _ in bn_all], rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Episode Return")
    ax2.set_title("Congested Bottleneck N=6 Stress Comparison (500K)")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    for d in (OUT_DIR, ROOT / "paper" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig4_bandwidth_and_bottleneck_stress.png")
        fig.savefig(d / "fig4_bandwidth_and_bottleneck_stress.pdf")
    plt.close(fig)


def fig5_ml_dl_comparison() -> None:
    ml_json = ROOT / "artifacts" / "research_suite" / "ml_dl_baselines" / "ml_dl_benchmark_summary.json"
    comp_csv = ROOT / "artifacts" / "research_suite" / "evaluation_500k_v3" / "comparisons_500k_final.csv"
    if not ml_json.exists():
        print("[skip] ml_dl_benchmark_summary.json not ready yet; skipping fig5.")
        return

    data = json.loads(ml_json.read_text(encoding="utf-8"))
    comp_rows = [r for r in load_csv(comp_csv) if r["scenario"] == "default_ge"]
    comp_map = {r["model"]: r for r in comp_rows}

    entries: List[Tuple[str, float, float, float, float, str]] = []
    # (label, return_mean, orders_mean, collisions_mean, ci95, family_color)
    for r in data.get("ml", []):
        entries.append((r["model"].replace(" (ML)", ""), float(r["return_mean"]), float(r["orders_mean"]), float(r["collisions_mean"]), float(r["return_ci95"]), "#64748b"))
    for r in data.get("supervised_dl", []):
        entries.append((r["model"].replace(" (Supervised BC)", "").replace(" (Temporal BC)", "").replace(" (Attn BC)", ""), float(r["return_mean"]), float(r["orders_mean"]), float(r["collisions_mean"]), float(r["return_ci95"]), "#0ea5e9"))
    for r in data.get("discrete_rl", []):
        entries.append((r["model"].replace(" (Discrete Deep RL)", " (50K)").replace(" (Value-Decomp CTDE)", " (50K)"), float(r["return_mean"]), float(r["orders_mean"]), float(r["collisions_mean"]), float(r["return_ci95"]), "#8b5cf6"))

    rl_refs = [
        ("Heuristic-A*", "#475569"),
        ("Dense MAPPO", "#dc2626"),
        ("MAPPO (No Comm)", "#10b981"),
        ("IPPO", "#059669"),
        ("R2C-MAPPO v3.1 (Ours, th=0.65)", "#1d4ed8"),
    ]
    for m, col in rl_refs:
        if m in comp_map:
            r = comp_map[m]
            entries.append((short_label(m), float(r["return_mean"]), float(r["orders_mean"]), float(r["collisions_mean"]), float(r["return_ci95"]), col))

    entries.sort(key=lambda t: t[1])
    labels = [e[0] for e in entries]
    rets = [e[1] for e in entries]
    ords = [e[2] for e in entries]
    colls = [e[3] for e in entries]
    cis = [e[4] for e in entries]
    cols = [e[5] for e in entries]

    y = np.arange(len(entries))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)

    bars = ax1.barh(y, rets, xerr=cis, color=cols, height=0.66, capsize=3, error_kw=dict(ecolor="#334155", lw=1.0))
    ax1.axvline(0.0, color="#94a3b8", lw=0.9)
    for bar, val, ci in zip(bars, rets, cis):
        if val >= 0:
            xpos = val + ci + 1.3
            ha = "left"
        else:
            xpos = val - ci - 1.3
            ha = "right"
        ax1.text(xpos, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", ha=ha, fontsize=7.8, fontweight="bold", color="#0f172a")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlim(-25, 66)
    ax1.set_xlabel("Evaluated Episode Return (3 Seeds, ±95% CI)")
    ax1.set_title("Cross-Paradigm Episode Return (ML vs. DL vs. RL)")
    ax1.grid(True, axis="x", alpha=0.6)

    w = 0.36
    ax2.barh(y + w / 2, ords, height=w, color="#2563eb", label="Completed Orders / Ep")
    ax2.barh(y - w / 2, [c / 20.0 for c in colls], height=w, color="#f97316", alpha=0.85, label="Collisions / 20")
    for idx, (o, c) in enumerate(zip(ords, colls)):
        ax2.text(max(o, c / 20.0) + 0.25, idx, f"{o:.2f} ord | {c:.1f} coll", va="center", ha="left", fontsize=7.3, color="#334155")
    ax2.set_xlim(0, 16.5)
    ax2.set_xlabel("Throughput (Orders) & Scaled Collisions (Collisions / 20)")
    ax2.set_title("Order Completion vs. Physical Collisions")
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    for d in (OUT_DIR, ROOT / "paper" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig5_ml_dl_comparison.png")
        fig.savefig(d / "fig5_ml_dl_comparison.pdf")
    plt.close(fig)


def fig6_ablation_progression() -> None:
    stage_variants = [
        ("E0 v2 (Baseline)", "phase1a_w1.csv", "E0_orig_r2c_v2", "#94a3b8"),
        ("E3 Raw Re-Enc.", "phase1a_w2.csv", "E3_raw_reencode_cache", "#64748b"),
        ("E5 Min-k=1", "phase1b_w2.csv", "E5_routing_min_k1", "#f59e0b"),
        ("E7a ResMLP", "phase1c_w1.csv", "E7a_res_mlp_stability", "#0ea5e9"),
        ("E7b GRU+Stab.", "phase1c_w1.csv", "E7b_gru_stability", "#0284c7"),
        ("E8e Regress.", "phase2_e8e.csv", "E8e_v3_proven_core", "#dc2626"),
        ("E9a AgentCritic", "phase3_w1.csv", "E9a_v3_agent_state_critic", "#2563eb"),
        ("E10f v3.1 (50K)", "phase4_e10f.csv", "E10f_v3_ctde_stdclip_t030", "#1d4ed8"),
    ]
    v_labels, v_rets, v_cis, v_cols = [], [], [], []
    for lbl, fn, var, col in stage_variants:
        rows = load_csv(ROOT / "artifacts" / "research_suite" / "v3_ablations" / fn)
        hit = [r for r in rows if r["variant"] == var and r["deterministic"] == "True" and r["checkpoint"] == "best_val"]
        if hit:
            v_labels.append(lbl)
            v_rets.append(float(hit[0]["return_mean"]))
            v_cis.append(float(hit[0]["return_ci95"]))
            v_cols.append(col)

    budgets = [50, 100, 250, 500]
    e10f_curve = []
    e10g_curve = []
    e7b_curve = []
    for b in budgets:
        if b == 50:
            r_10f = [r for r in load_csv(ROOT / "artifacts/research_suite/v3_ablations/phase4_e10f.csv") if r["deterministic"] == "True" and r["checkpoint"] == "best_val"][0]
            r_7b = [r for r in load_csv(ROOT / "artifacts/research_suite/v3_ablations/phase1c_w1.csv") if r["variant"] == "E7b_gru_stability" and r["deterministic"] == "True" and r["checkpoint"] == "best_val"][0]
            e10f_curve.append(float(r_10f["return_mean"]))
            e7b_curve.append(float(r_7b["return_mean"]))
            e10g_curve.append(None)
        else:
            p_10f = ROOT / f"artifacts/research_suite/v3_ablations/budget_{b}k/e10f_{b}k.csv"
            p_10g = ROOT / f"artifacts/research_suite/v3_ablations/budget_{b}k/e10g_{b}k.csv"
            p_7b = ROOT / f"artifacts/research_suite/v3_ablations/budget_{b}k/e7b_{b}k.csv"
            e10f_curve.append(float([r for r in load_csv(p_10f) if r["deterministic"] == "True" and r["checkpoint"] == "final"][0]["return_mean"]))
            e10g_curve.append(float([r for r in load_csv(p_10g) if r["deterministic"] == "True" and r["checkpoint"] == "final"][0]["return_mean"]))
            if p_7b.exists():
                e7b_curve.append(float([r for r in load_csv(p_7b) if r["deterministic"] == "True" and r["checkpoint"] == "final"][0]["return_mean"]))
            else:
                e7b_curve.append(None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(v_labels))
    bars = ax1.bar(x, v_rets, yerr=v_cis, capsize=3, color=v_cols, width=0.62, error_kw=dict(ecolor="#334155", lw=1.0))
    for b, val, ci in zip(bars, v_rets, v_cis):
        ax1.text(b.get_x() + b.get_width() / 2, val + ci + 0.65, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(v_labels, rotation=24, ha="right", fontsize=8.0)
    ax1.set_ylim(0, 31.5)
    ax1.set_ylabel("50K Deterministic Eval Return (3 Seeds)")
    ax1.set_title("Stage-1 Architectural Evolution Ablation (v2 -> v3.1)")
    ax1.grid(True, axis="y", alpha=0.6)

    ax2.plot(budgets, e10f_curve, marker="*", markersize=11, lw=2.4, color="#1d4ed8", label="R2C-MAPPO v3.1 (E10f)")
    g_x = [b for b, v in zip(budgets, e10g_curve) if v is not None]
    g_y = [v for v in e10g_curve if v is not None]
    ax2.plot(g_x, g_y, marker="D", markersize=7, lw=2.0, ls="--", color="#0284c7", label="R2C-MAPPO v3.2 Sparse (E10g)")
    b7_x = [b for b, v in zip(budgets, e7b_curve) if v is not None]
    b7_y = [v for v in e7b_curve if v is not None]
    ax2.plot(b7_x, b7_y, marker="s", markersize=6.5, lw=1.8, ls="-.", color="#f59e0b", label="GRU+Stab. Early v3 (E7b)")
    ax2.scatter([50], [2.47], color="#94a3b8", marker="X", s=85, zorder=5, label="Legacy v2 (E0 @ 50K: 2.47)")

    offsets_10f = {50: (-6, 3.8), 100: (14, -4.6), 250: (0, 2.5), 500: (-12, 2.5)}
    for bx, vy in zip(budgets, e10f_curve):
        dx, dy = offsets_10f[bx]
        ax2.annotate(f"{vy:.2f}", xy=(bx, vy), xytext=(bx + dx, vy + dy), ha="center", fontsize=8.0, fontweight="bold", color="#1e3a8a")

    ax2.set_xticks(budgets)
    ax2.set_xticklabels(["50K", "100K", "250K", "500K"])
    ax2.set_xlim(20, 535)
    ax2.set_ylim(0, 61)
    ax2.set_xlabel("Training Step Budget")
    ax2.set_ylabel("Deterministic Validation / Test Return")
    ax2.set_title("Multi-Budget Convergence Scaling (50K -> 500K)")
    ax2.grid(True, alpha=0.6)
    ax2.legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    for d in (OUT_DIR, ROOT / "paper" / "figures"):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig6_ablation_progression.png")
        fig.savefig(d / "fig6_ablation_progression.pdf")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_pareto_return_vs_messages()
    fig2_training_progression_curves()
    fig3_bottleneck_fleet_scalability()
    fig4_bandwidth_and_bottleneck_stress()
    fig5_ml_dl_comparison()
    fig6_ablation_progression()
    print(f"Generated publication figure suite (PNG+PDF) -> {OUT_DIR} & paper/figures")


if __name__ == "__main__":
    main()
