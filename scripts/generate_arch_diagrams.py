"""
Generate publication-grade IEEE architectural diagrams (300 DPI PNG + Vector PDF)
matching DSAA 2026 visual clarity for R2C-MAPPO:
  1. fig_arch_overview  (Key Challenges & Four Core Architectural Innovations C1-C4)
  2. fig_arch_pipeline  (Complete 6-Stage End-to-End R2C-MAPPO CTDE System Architecture)
Saves copies to both artifacts/research_suite/figures/ and paper/figures/.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [
    ROOT / "artifacts" / "research_suite" / "figures",
    ROOT / "paper" / "figures",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.3,
    radius: float = 0.012,
    zorder: int = 2,
    ls: str = "-",
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
    style: str = "-|>,head_length=5.5,head_width=3.2",
):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _save_all(fig: plt.Figure, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)


def generate_fig_arch_overview() -> None:
    """
    Fig 1 (DSAA Style): Channel/coordination failure modes vs. R2C-MAPPO C1-C4 innovations
    with a dedicated right-hand empirical impact badge column (zero text overlap).
    """
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.962,
        "Channel Challenges vs. R2C-MAPPO Architectural Mechanisms",
        ha="center", va="center", fontsize=13.0, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.922,
        "Diagnosed MARL failure modes under Gilbert-Elliott burst drops, 256 B/step bandwidth caps, and multi-robot congestion",
        ha="center", va="center", fontsize=8.8, color="#475569",
    )

    # Column Headers (y = 0.840 .. 0.884)
    _box(ax, 0.020, 0.840, 0.355, 0.044, fc="#fee2e2", ec="#ef4444", lw=1.0, radius=0.008)
    ax.text(0.197, 0.862, "FAILURE MODE IN BASELINE MARL", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#991b1b")

    _box(ax, 0.425, 0.840, 0.420, 0.044, fc="#dbeafe", ec="#2563eb", lw=1.0, radius=0.008)
    ax.text(0.635, 0.862, "R2C-MAPPO MECHANISM (DECENTRALIZED)", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#1e3a8a")

    _box(ax, 0.858, 0.840, 0.122, 0.044, fc="#dcfce7", ec="#16a34a", lw=1.0, radius=0.008)
    ax.text(0.919, 0.862, "VERIFIED GAIN", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#166534")

    rows = [
        {
            "prob_title": "1. Channel Saturation & Queue Collapse",
            "prob_body": "Dense all-to-all broadcast emits 1,440–3,600 msgs/ep,\noverflowing 256 B/step caps (PDR collapses to 0.10).",
            "sol_tag": "C1",
            "sol_title": "Risk- & Information-Aware Triggering",
            "sol_body": "GRU latent + local TTC risk estimator gates Bernoulli\ntransmissions (eval threshold $\\tau=0.65$) $\\rightarrow$ 10.7 msgs/ep.",
            "badge_top": "-99.3%",
            "badge_sub": "Channel Traffic",
        },
        {
            "prob_title": "2. Fragile / Occluded Peer Links",
            "prob_body": "Fixed top-k or attention-broadcast routes blind traffic\nacross blocked LoS racks or burst-faded RF links.",
            "sol_tag": "C2",
            "sol_title": "Reliability-Aware Adaptive Top-K Router",
            "sol_body": "Decentralized pairwise risk $\\times$ AoI $\\times$ causal ACK\nscores select $K_t \\in \\{0..3\\}$ peers without replacement.",
            "badge_top": "100% PDR",
            "badge_sub": "@ 256 B/step Cap",
        },
        {
            "prob_title": "3. Embedding Drift Across Stale AoI",
            "prob_body": "Caching hidden latent vectors invalidates actor features\nas PPO updates shift encoder weights across $\\Delta_{ij}$ steps.",
            "sol_tag": "C3",
            "sol_title": "Raw-State Re-Encoding & Kinematic Fusion",
            "sol_body": "80 B packets carry 12D raw sender state + $[p, v]$,\nre-encoded on receipt and fused with $+8\\mathrm{D}$ urgency.",
            "badge_top": "0% Drift",
            "badge_sub": "Across Cached AoI",
        },
        {
            "prob_title": "4. Value-Clip Trap & Norm. Leakage",
            "prob_body": "Fixed $\\epsilon=0.2$ critic clip traps returns on $[-15, +60]$;\nnormalized pooling hides stale cache silence ($w \\rightarrow 1$).",
            "sol_tag": "C4",
            "sol_title": "Freshness Gate & Std-Scaled CTDE",
            "sol_body": "Gate $g_{\\mathrm{fresh}} = \\sum w_j \\tilde{w}_j$ attenuates aged cache;\nstd-scaled critic clip + cosine LR stabilize convergence.",
            "badge_top": "+126.7%",
            "badge_sub": "vs Dense @ 256B",
        },
    ]

    y_tops = [0.650, 0.460, 0.270, 0.080]
    row_h = 0.162

    for r, yb in zip(rows, y_tops):
        # Left problem card
        _box(ax, 0.020, yb, 0.355, row_h, fc="#fff5f5", ec="#fca5a5", lw=1.2, radius=0.010)
        ax.text(0.036, yb + row_h - 0.036, r["prob_title"], ha="left", va="center",
                fontsize=9.1, fontweight="bold", color="#991b1b")
        ax.text(0.036, yb + 0.055, r["prob_body"], ha="left", va="center",
                fontsize=8.0, color="#475569", linespacing=1.35)

        # Bridge arrow in open gap [0.375, 0.425]
        _arrow(ax, 0.379, yb + row_h / 2, 0.421, yb + row_h / 2, color="#2563eb", lw=2.0)

        # Center solution card
        _box(ax, 0.425, yb, 0.420, row_h, fc="#f8fafc", ec="#3b82f6", lw=1.3, radius=0.010)
        _box(ax, 0.440, yb + row_h - 0.056, 0.038, 0.040, fc="#1d4ed8", ec="#1e40af", lw=0.8, radius=0.007)
        ax.text(0.459, yb + row_h - 0.036, r["sol_tag"], ha="center", va="center",
                fontsize=8.4, fontweight="bold", color="white")
        ax.text(0.488, yb + row_h - 0.036, r["sol_title"], ha="left", va="center",
                fontsize=9.1, fontweight="bold", color="#0f172a")
        ax.text(0.440, yb + 0.054, r["sol_body"], ha="left", va="center",
                fontsize=8.0, color="#334155", linespacing=1.35)

        # Right verified metric card
        _box(ax, 0.858, yb, 0.122, row_h, fc="#f0fdf4", ec="#22c55e", lw=1.2, radius=0.010)
        ax.text(0.919, yb + 0.100, r["badge_top"], ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#15803d")
        ax.text(0.919, yb + 0.050, r["badge_sub"], ha="center", va="center",
                fontsize=7.6, color="#166534")

    ax.text(
        0.5, 0.028,
        "Aggregate Impact: Rank #1 across 12 RF channel scenarios (53.51 return @ 10.7 msgs/ep) and Bottleneck N=6 stress (up to 49.89 vs. 22.96–37.54 baselines).",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1e3a8a",
    )

    _save_all(fig, "fig_arch_overview")
    plt.close(fig)


def generate_fig_arch_pipeline() -> None:
    """
    Fig 2 (DSAA Style): Complete End-to-End 6-Stage R2C-MAPPO CTDE Architecture.
    Clean non-overlapping signal channels and math notation.
    """
    fig, ax = plt.subplots(figsize=(13.6, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.968,
        "R2C-MAPPO End-to-End Architecture: Decentralized Execution & Centralized Training",
        ha="center", va="center", fontsize=13.2, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.935,
        "Strict CTDE isolation: solid execution pipeline runs locally per robot i; dashed purple block executes solely during centralized PPO updates",
        ha="center", va="center", fontsize=8.7, color="#475569",
    )

    # Outer decentralized box
    _box(ax, 0.015, 0.235, 0.970, 0.675, fc="#f8fafc", ec="#94a3b8", lw=1.2, radius=0.014, zorder=1)
    ax.text(0.028, 0.892, "DECENTRALIZED PER-AGENT EXECUTION LOOP (ROBOT $i \\in \\{1..N\\}$, NO GLOBAL STATE ACCESS)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color="#334155")

    # --- STAGE 1: Perception & Risk ---
    _box(ax, 0.028, 0.560, 0.205, 0.305, fc="#eff6ff", ec="#2563eb", lw=1.4, radius=0.011)
    ax.text(0.130, 0.846, "1. Perception & Risk", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e3a8a")

    _box(ax, 0.038, 0.752, 0.185, 0.072, fc="white", ec="#93c5fd", lw=1.0, radius=0.008)
    ax.text(0.130, 0.788, "Local Observation $\\mathbf{o}_i^t$ (47D)\nLiDAR, Ego Vel, Goal, Neighbor Tail", ha="center", va="center", fontsize=7.5, color="#0f172a", linespacing=1.25)

    _box(ax, 0.038, 0.662, 0.185, 0.070, fc="#dbeafe", ec="#3b82f6", lw=1.0, radius=0.008)
    ax.text(0.130, 0.697, "TemporalContextEncoder\nMLP + GRUCell $\\rightarrow \\mathbf{z}_i^t$ (64D)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1e3a8a", linespacing=1.25)

    _box(ax, 0.038, 0.574, 0.185, 0.068, fc="#fef2f2", ec="#ef4444", lw=1.0, radius=0.008)
    ax.text(0.130, 0.608, "InteractionRiskEstimator\nTTC + Clear (6D) $\\rightarrow (R_i^t, \\sigma_i^t)$", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#991b1b", linespacing=1.25)

    _arrow(ax, 0.130, 0.752, 0.130, 0.734, color="#2563eb", lw=1.2)
    _arrow(ax, 0.130, 0.662, 0.130, 0.644, color="#dc2626", lw=1.2)

    # --- STAGE 2: Sparse Trigger & Adaptive Router ---
    _box(ax, 0.255, 0.560, 0.220, 0.305, fc="#fefce8", ec="#ca8a04", lw=1.4, radius=0.011)
    ax.text(0.365, 0.846, "2. Sparse Trigger & Router", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#854d0e")

    _box(ax, 0.266, 0.735, 0.198, 0.088, fc="white", ec="#eab308", lw=1.0, radius=0.008)
    ax.text(0.365, 0.779, "RiskInfoEventTrigger\n$[\\mathbf{z}_i, R_i, \\sigma_i, \\Delta o, \\bar{\\Delta}, \\bar{\\Sigma}, \\bar{\\rho}_i, cd]$\n$\\rightarrow$ Bernoulli $g_i^t \\in \\{0,1\\}$ ($\\tau=0.65$)",
            ha="center", va="center", fontsize=7.3, color="#0f172a", linespacing=1.25)

    _box(ax, 0.266, 0.574, 0.198, 0.132, fc="#fef9c3", ec="#ca8a04", lw=1.0, radius=0.008)
    ax.text(0.365, 0.640, "ReliabilityAdaptiveRouter\n1) Count Head $\\rightarrow K_i^t \\in \\{0..3\\}$\n2) Pairwise Scorer (64+6D):\n   $R_{ij}, d_{ij}, \\Delta_{ij}, \\Sigma_{ij},$ ACK $\\hat{\\rho}_{ij}$\n$\\rightarrow$ Top-$K$ w/o replacement",
            ha="center", va="center", fontsize=7.2, color="#713f12", linespacing=1.24)

    _arrow(ax, 0.365, 0.735, 0.365, 0.708, color="#a16207", lw=1.3)
    ax.text(0.376, 0.722, "if $g_i^t=1$", ha="left", va="center", fontsize=7.1, fontweight="bold", color="#854d0e")

    _arrow(ax, 0.224, 0.697, 0.264, 0.775, color="#2563eb", lw=1.4)
    _arrow(ax, 0.224, 0.608, 0.264, 0.752, color="#dc2626", lw=1.2)

    # --- STAGE 3: Wire Packet & Stochastic RF Channel ---
    _box(ax, 0.497, 0.560, 0.220, 0.305, fc="#fff7ed", ec="#ea580c", lw=1.4, radius=0.011)
    ax.text(0.607, 0.846, "3. Wire Packet & RF Channel", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#9a3412")

    _box(ax, 0.508, 0.738, 0.198, 0.084, fc="white", ec="#fb923c", lw=1.0, radius=0.008)
    ax.text(0.607, 0.780, "Raw-State Wire Packet (80 B)\n[12D raw $\\mathbf{m}_i$ + 16B $[p,v]$ + 16B hdr]\n(Zero Encoder Drift Across AoI)",
            ha="center", va="center", fontsize=7.3, color="#0f172a", linespacing=1.25)

    _box(ax, 0.508, 0.574, 0.198, 0.136, fc="#ffedd5", ec="#ea580c", lw=1.1, radius=0.008)
    ax.text(0.607, 0.642, "StochasticChannelSimulator $\\mathcal{C}$\n• Gilbert-Elliott Burst Drops\n• Random Delay (0–200 ms)\n• 256 B/step Bandwidth Cap\n• Range & Rack LoS Occlusion",
            ha="center", va="center", fontsize=7.2, color="#7c2d12", linespacing=1.24)

    _arrow(ax, 0.607, 0.738, 0.607, 0.712, color="#ea580c", lw=1.3)
    _arrow(ax, 0.466, 0.645, 0.506, 0.775, color="#b45309", lw=1.4)

    # Causal ACK feedback loop cleanly inside channel gap (single-line above green path)
    _arrow(ax, 0.508, 0.610, 0.466, 0.610, color="#dc2626", lw=1.2, ls="--", rad=-0.28)
    ax.text(0.487, 0.544, "Causal ACK $\\hat{\\rho}_{ij}$", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#b91c1c")

    # --- STAGE 4: AoI Cache & Stale Fusion ---
    _box(ax, 0.738, 0.560, 0.234, 0.305, fc="#f0fdf4", ec="#16a34a", lw=1.4, radius=0.011)
    ax.text(0.855, 0.846, "4. AoI Cache & Stale Fusion", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#14532d")

    _box(ax, 0.749, 0.720, 0.212, 0.102, fc="white", ec="#4ade80", lw=1.0, radius=0.008)
    ax.text(0.855, 0.771, "AoIMessageCache (TTL=5 steps)\n$\\Delta_{ij} = t - u_{ij}$, $\\Sigma_{ij} = \\sigma_0 + q\\Delta_{ij}$\n$\\hat{\\mathbf{p}}_j = \\mathbf{p}_j + \\mathbf{v}_j \\Delta_{ij}$ (Vel. Extrap.)",
            ha="center", va="center", fontsize=7.3, color="#0f172a", linespacing=1.25)

    _box(ax, 0.749, 0.574, 0.212, 0.124, fc="#dcfce7", ec="#16a34a", lw=1.0, radius=0.008)
    ax.text(0.855, 0.636, "Raw Re-Encode + Kinematic Fusion\n$w_j = \\exp(-\\alpha\\Delta_{ij})(1 - 0.5\\Sigma_{ij})$\n$\\bar{\\mathbf{m}}_i = g_{\\mathrm{fresh}} \\sum \\tilde{w}_j \\mathrm{ReEnc}(\\mathbf{m}_j)$\nFuse $+8\\mathrm{D}$ Urgency $\\rightarrow \\mathbf{c}_i^t$ (16D)",
            ha="center", va="center", fontsize=7.2, color="#14532d", linespacing=1.23)

    _arrow(ax, 0.855, 0.720, 0.855, 0.700, color="#15803d", lw=1.3)
    _arrow(ax, 0.707, 0.642, 0.747, 0.768, color="#ea580c", lw=1.4)

    # --- STAGE 5: Decentralized Continuous Actor + Dynamic Env ---
    _box(ax, 0.220, 0.260, 0.485, 0.190, fc="#eef2ff", ec="#4f46e5", lw=1.5, radius=0.011)
    ax.text(0.462, 0.428, "5. Decentralized Continuous Control Policy (Execution)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#312e81")

    _box(ax, 0.238, 0.282, 0.235, 0.116, fc="white", ec="#818cf8", lw=1.0, radius=0.008)
    ax.text(0.355, 0.340, "Latent-Context Concatenation\n$[\\mathbf{z}_i^t\\ (64\\mathrm{D}) \\parallel \\mathbf{c}_i^t\\ (16\\mathrm{D})] \\in \\mathbb{R}^{80}$\n(Zero Global State at Execution)",
            ha="center", va="center", fontsize=7.5, color="#0f172a", linespacing=1.28)

    _box(ax, 0.500, 0.282, 0.186, 0.116, fc="#e0e7ff", ec="#4338ca", lw=1.1, radius=0.008)
    ax.text(0.593, 0.340, "ContinuousActor $\\pi_\\theta$\nGaussian / Beta Head\n$\\mathbf{a}_i^t = (v_x, v_y) \\in \\mathcal{B}_2$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#312e81", linespacing=1.28)

    _arrow(ax, 0.474, 0.340, 0.498, 0.340, color="#4338ca", lw=1.4)

    # Clean non-crossing Signal Channels to Stage 5:
    # z_i^t comes down on the far left (x=0.13 -> x=0.236)
    _arrow(ax, 0.130, 0.558, 0.236, 0.340, color="#2563eb", lw=1.5, rad=0.22)
    ax.text(0.112, 0.420, "$\\mathbf{z}_i^t$ (64D)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1e40af")

    # c_i^t lands cleanly on top edge of Stage 5 box above internal title, well below ACK text
    _arrow(ax, 0.855, 0.558, 0.365, 0.452, color="#16a34a", lw=1.5, rad=0.08)
    ax.text(0.680, 0.504, "$\\mathbf{c}_i^t$ (16D) + $\\Delta_{ij}$ freshness context", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#166534")

    # Dynamic Warehouse Env box on bottom-right
    _box(ax, 0.745, 0.260, 0.227, 0.190, fc="#f1f5f9", ec="#64748b", lw=1.2, radius=0.011)
    ax.text(0.858, 0.424, "Dynamic Warehouse Env", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0f172a")
    ax.text(0.858, 0.336, "Continuous 2D Kinematics,\nDynamic Tasks, LiDAR & Collisions\n$\\rightarrow$ Reward $r_i^t$ + Next $\\mathbf{o}_i^{t+1}$",
            ha="center", va="center", fontsize=7.4, color="#334155", linespacing=1.30)
    _arrow(ax, 0.688, 0.340, 0.743, 0.340, color="#334155", lw=1.5)

    # --- STAGE 6: Centralized CTDE Training Engine ---
    _box(ax, 0.015, 0.018, 0.970, 0.188, fc="#faf5ff", ec="#7c3aed", lw=1.4, ls="--", radius=0.014, zorder=1)
    ax.text(0.028, 0.184, "6. CENTRALIZED CTDE TRAINING ENGINE (TRAINING-ONLY: CRITIC, AUXILIARY RECONSTRUCTION & PPO)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color="#5b21b6")

    _box(ax, 0.028, 0.036, 0.295, 0.122, fc="white", ec="#a855f7", lw=1.1, radius=0.009)
    ax.text(0.175, 0.097, "CentralizedValueCritic $V_\\phi$\nInput: $[\\mathbf{o}_i^t\\ (47\\mathrm{D}) \\parallel \\mathbf{s}_{\\mathrm{norm}}^t\\ (90\\mathrm{D})] \\in \\mathbb{R}^{137}$\nStd-Scaled PPO Value Clip + GAE ($\\lambda=0.95$)",
            ha="center", va="center", fontsize=7.4, color="#3b0764", linespacing=1.28)

    _box(ax, 0.348, 0.036, 0.305, 0.122, fc="white", ec="#a855f7", lw=1.1, radius=0.009)
    ax.text(0.500, 0.097, "Multi-Head Policy & Comm Gradients\nJoint Clipped PPO over $(a_i, g_i, K_i, j_{1..K})$\n+ Cosine LR Schedule ($\\eta_{\\min}=0.15\\eta_0$)",
            ha="center", va="center", fontsize=7.4, color="#3b0764", linespacing=1.28)

    _box(ax, 0.678, 0.036, 0.294, 0.122, fc="white", ec="#a855f7", lw=1.1, radius=0.009)
    ax.text(0.825, 0.097, "Training-Only Auxiliary Heads\n• $\\mathcal{L}_{\\mathrm{risk}}$ ($\\lambda_r=0.10$): BCE/MSE on true collision/miss\n• $\\mathcal{L}_{\\mathrm{msg}}$ ($\\lambda_m=0.05$): Raw-packet kinematic dec.",
            ha="center", va="center", fontsize=7.4, color="#3b0764", linespacing=1.28)

    # Arrows: Env trajectory feeds CTDE; Critic feeds PPO grads; Aux feeds PPO; Gradients go up at x=0.58 (well to the right of Stage 6 header text!)
    _arrow(ax, 0.858, 0.258, 0.858, 0.208, color="#7c3aed", lw=1.2, ls="--")
    _arrow(ax, 0.324, 0.097, 0.346, 0.097, color="#7c3aed", lw=1.3, ls="--")
    _arrow(ax, 0.677, 0.097, 0.655, 0.097, color="#7c3aed", lw=1.3, ls="--")
    _arrow(ax, 0.580, 0.206, 0.580, 0.258, color="#7c3aed", lw=1.4, ls="--")
    ax.text(0.592, 0.222, "Gradient Updates", ha="left", va="center", fontsize=7.2, fontweight="bold", color="#6d28d9")

    _save_all(fig, "fig_arch_pipeline")
    plt.close(fig)


def main() -> None:
    generate_fig_arch_overview()
    generate_fig_arch_pipeline()
    print("Generated clean fig_arch_overview and fig_arch_pipeline (PNG+PDF).")


if __name__ == "__main__":
    main()
