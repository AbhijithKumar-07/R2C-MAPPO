# Overleaf Import Guide — R2C-MAPPO IEEE Paper

Because `pdflatex` is not installed locally on this Windows machine, the complete publication manuscript has been prepared for instant compilation in **Overleaf**:

## Directory Structure
- `main.tex`: Two-column `IEEEtran` conference paper (`\documentclass[conference]{IEEEtran}`) following the DSAA 2026 structural conventions (Abstract, Index Terms, Section I + Main Contributions, Section II + Table I Literature Survey, Section III Proposed Methodology + Algorithm 1, Section IV Experimental Setup + Table II Hyperparameters, Section V Results and Discussion across ML / DL / SOTA / Bottleneck Stress / Ablation Tables + 8 Vector PDF Figures, Section VI Conclusion).
- `references.bib`: Verified 28-entry IEEE BibTeX bibliography covering foundational CTDE MARL, communication protocols, event-triggered bandwidth scheduling, AoI-aware robotics, and behavioral cloning.
- `figures/*.pdf` & `figures/*.png`: Vector PDF and 300 DPI PNG assets referenced directly via `figures/...`.

## Steps to Compile on Overleaf
1. Zip the entire `paper/` folder (containing `main.tex`, `references.bib`, and `figures/`).
2. In Overleaf, select **New Project → Upload Project** and choose the zip archive.
3. Under **Menu → Settings**, confirm **Compiler = pdfLaTeX** and **TeX Live version = 2023 or newer**.
4. Click **Recompile**.

> **Note:** All numerical results in Tables II–VII and Figures 1–8 trace directly to persisted artifacts in `artifacts/research_suite/` (`comparisons_500k_final.csv`, `generalization_500k_final.csv`, `bottleneck_stress_final.csv`, `statistical_tests_500k_final.json`, `v3_ablations/*.csv`, `ablation/ablation_summary.csv`, and `ml_dl_baselines/ml_dl_benchmark_summary.json`).
