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
            dx, dy = (0.55, -2.5)
        elif "v3.1" in model:
            dx, dy = (1.18, 1.2)
        ax.annotate(
            f"{short_label(model)}\n({np.mean(vals['msgs']):.1f} msgs, {y:.2f})",
            xy=(x, y),
            xytext=(x * dx, y + dy),
            fontsize=8.2,
            fontweight="bold" if is_r2c else "normal",
            color="#0f172a" if is_r2c else "#334155",
            arrowprops=dict(arrowstyle="-", color="#cbd5e1", lw=0.7) if is_r2c else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.8, 3200)
    ax.set_ylim(23, 58)
    ax.set_xlabel("Attempted Messages per Episode (+1, log scale)")
    ax.set_ylabel("Mean Episode Return across 12 Network Regimes")
    ax.set_title("500K Communication-Efficiency Pareto Frontier (12-Scenario Mean, 3 Seeds)")
    ax.grid(True, which="both", alpha=0.65)
    fig.savefig(OUT_DIR / "fig1_pareto_return_vs_messages.png")
    fig.savefig(OUT_DIR / "fig1_pareto_return_vs_messages.pdf")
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
    fig.savefig(OUT_DIR / "fig2_training_progression_curves.png")
    fig.savefig(OUT_DIR / "fig2_training_progression_curves.pdf")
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
    fig.savefig(OUT_DIR / "fig3_bottleneck_fleet_scalability.png")
    fig.savefig(OUT_DIR / "fig3_bottleneck_fleet_scalability.pdf")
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
    fig.savefig(OUT_DIR / "fig4_bandwidth_and_bottleneck_stress.png")
    fig.savefig(OUT_DIR / "fig4_bandwidth_and_bottleneck_stress.pdf")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_pareto_return_vs_messages()
    fig2_training_progression_curves()
    fig3_bottleneck_fleet_scalability()
    fig4_bandwidth_and_bottleneck_stress()
    print(f"Generated 4 publication figure pairs (PNG+PDF) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
