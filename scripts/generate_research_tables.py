"""
Script to generate empirical metrics for the Minor Project Research Proposal:
- Table 8: Quantitative Model Comparisons (Random, Tabular Q, DQN, IPPO, MAPPO, QMIX, CommNet, IC3Net, TarMAC, Proposed Comm-MAPPO).
- Table 9: Component-Level Ablation Configurations (Variants A, B, C, D, E).
Exports both Markdown and LaTeX tables.
"""

import sys
from pathlib import Path
import json

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.rl.benchmarks.benchmark_evaluator import BenchmarkEvaluator


def main():
    print("=" * 80)
    print("EXECUTING MULTI-SEED BENCHMARK EVALUATIONS FOR RESEARCH PAPER")
    print("Seeds: [42, 101, 202, 303, 404] | Episodes/seed: 10 | Max steps/ep: 80")
    print("=" * 80)

    evaluator = BenchmarkEvaluator(seeds=[42, 101, 202, 303, 404], episodes_per_seed=10, max_steps_per_ep=80)

    print("\n[1/2] Running Table 8 Model Comparisons...")
    table_8_metrics = evaluator.run_table_8_evaluations()

    print("\n[2/2] Running Table 9 Ablation Studies...")
    table_9_metrics = evaluator.run_table_9_ablations()

    # Save output artifacts
    output_dir = ROOT_DIR / "docs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Format Markdown
    md_content = []
    md_content.append("# Empirical Benchmark Results for Research Paper\n")
    md_content.append("## Table 8. Quantitative Model Comparisons (Populated Measured Results)\n")
    md_content.append("| Model | Category | Success % ↑ | Team Return ↑ | Messages / Ep. ↓ | Bytes / Ep. ↓ | Collision Rate ↓ |")
    md_content.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    for m in table_8_metrics:
        msgs_str = f"{m.messages_per_ep_mean} ± {m.messages_per_ep_std}" if m.messages_per_ep_mean > 0 else "0 (N/A)"
        bytes_str = f"{m.bytes_per_ep_mean} ± {m.bytes_per_ep_std}" if m.bytes_per_ep_mean > 0 else "0 (N/A)"
        md_content.append(
            f"| **{m.model_name}** | {m.category} | {m.success_rate}% | "
            f"{m.team_return_mean} ± {m.team_return_std} | {msgs_str} | {bytes_str} | {m.collision_rate} |"
        )

    md_content.append("\n---\n")
    md_content.append("## Table 9. Component-Level Ablation Configurations\n")
    md_content.append("| Variant | Comm Gate | Cost Penalty | Recipient Selection | Dynamic Awareness | Success % ↑ | Team Return ↑ | Messages / Ep. ↓ | Comm Reduction % ↑ |")
    md_content.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for a in table_9_metrics:
        m = a["metrics"]
        md_content.append(
            f"| **{a['variant']}** | {a['gate']} | {a['cost']} | {a['recipient']} | {a['dynamic']} | "
            f"{m.success_rate}% | {m.team_return_mean} ± {m.team_return_std} | "
            f"{m.messages_per_ep_mean} ± {m.messages_per_ep_std} | **{m.comm_reduction_pct}%** |"
        )

    # LaTeX Tables Generation
    latex_content = []
    latex_content.append("% Table 8: Quantitative Comparison Table (LaTeX)")
    latex_content.append("\\begin{table*}[t]")
    latex_content.append("\\centering")
    latex_content.append("\\caption{Quantitative comparison across baselines and proposed Comm-MAPPO on cooperative dynamic benchmarks (mean $\\pm$ std over 5 seeds).}")
    latex_content.append("\\label{tab:model_comparison}")
    latex_content.append("\\begin{tabular}{llccccc}")
    latex_content.append("\\toprule")
    latex_content.append("\\textbf{Model} & \\textbf{Category} & \\textbf{Success \\% \\uparrow} & \\textbf{Team Return \\uparrow} & \\textbf{Messages/ep. \\downarrow} & \\textbf{Bytes/ep. \\downarrow} & \\textbf{Collision Rate \\downarrow} \\\\")
    latex_content.append("\\midrule")
    for m in table_8_metrics:
        msgs_tex = f"{m.messages_per_ep_mean} $\\pm$ {m.messages_per_ep_std}" if m.messages_per_ep_mean > 0 else "0 (N/A)"
        bytes_tex = f"{m.bytes_per_ep_mean} $\\pm$ {m.bytes_per_ep_std}" if m.bytes_per_ep_mean > 0 else "0 (N/A)"
        latex_content.append(f"{m.model_name} & {m.category} & {m.success_rate}\\% & {m.team_return_mean} $\\pm$ {m.team_return_std} & {msgs_tex} & {bytes_tex} & {m.collision_rate} \\\\")
    latex_content.append("\\bottomrule")
    latex_content.append("\\end{tabular}")
    latex_content.append("\\end{table*}")

    latex_content.append("\n% Table 9: Component-Level Ablation Configurations (LaTeX)")
    latex_content.append("\\begin{table*}[t]")
    latex_content.append("\\centering")
    latex_content.append("\\caption{Component-level ablation study isolating gating, cost penalty, recipient selection, and dynamic awareness.}")
    latex_content.append("\\label{tab:ablation}")
    latex_content.append("\\begin{tabular}{lcccccccc}")
    latex_content.append("\\toprule")
    latex_content.append("\\textbf{Variant} & \\textbf{Gate} & \\textbf{Cost} & \\textbf{Recipient} & \\textbf{Dynamic} & \\textbf{Success \\% \\uparrow} & \\textbf{Return \\uparrow} & \\textbf{Msgs/ep. \\downarrow} & \\textbf{Reduction \\% \\uparrow} \\\\")
    latex_content.append("\\midrule")
    for a in table_9_metrics:
        m = a["metrics"]
        latex_content.append(f"{a['variant']} & {a['gate']} & {a['cost']} & {a['recipient']} & {a['dynamic']} & {m.success_rate}\\% & {m.team_return_mean} $\\pm$ {m.team_return_std} & {m.messages_per_ep_mean} $\\pm$ {m.messages_per_ep_std} & \\textbf{{{m.comm_reduction_pct}\\%}} \\\\")
    latex_content.append("\\bottomrule")
    latex_content.append("\\end{tabular}")
    latex_content.append("\\end{table*}")

    # Write files
    (output_dir / "RESEARCH_PAPER_RESULTS.md").write_text("\n".join(md_content), encoding="utf-8")
    (output_dir / "RESEARCH_PAPER_TABLES.tex").write_text("\n".join(latex_content), encoding="utf-8")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print(f"Results written to: {output_dir / 'RESEARCH_PAPER_RESULTS.md'}")
    print(f"LaTeX tables written to: {output_dir / 'RESEARCH_PAPER_TABLES.tex'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
