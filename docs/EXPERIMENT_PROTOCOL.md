# Experimental Protocol (`EXPERIMENT_PROTOCOL.md`)

**Umbrella Repository:** `CommMAPPO` · **Branch:** `main`  
**Proposed Algorithm:** `R2C-MAPPO` (`v2`, `v3`, `v3.1`, `v3.2 Sparse`)

---

## 1. Seed Splits, Training Parity & Reproducibility Controls

- **Disjoint procedural layout pools:** `TRAIN_LAYOUT_SEEDS` (`1000..2999`), `VAL_LAYOUT_SEEDS` (`5000..5499`), and `TEST_LAYOUT_SEEDS` (`6000..6499`).
- **Fixed multi-seed evaluation:** All benchmark campaigns train `3` seeds `[42, 101, 202]` with `num_envs=12`, `rollout_steps=128`, `max_steps=120`, and identical `WarehouseRewardConfig` (`progress_weight=5.0, pickup=4.0, delivery=10.0, on_time=2.0, collision_penalty=0.25, comm_msg_cost=0.01, comm_byte_cost=0.0001`).
- **Deterministic vs. Stochastic Separation:** Controlled ablations and progression checkpoints report `DET` (`deterministic=True`) and `STO` (`deterministic=False`) **separately**, on both `best_val.pt` and `final.pt`.
- **Persisted Artifacts:** Every seed persists `run_config.json` (SHA-256 config hash + hyperparameters), `train_history.json`, `best_val.pt`, `final.pt`, and `latest.pt`.

---

## 2. Four Experimental Stages

1. **Stage 1 Controlled Ablations (`50,688` steps × `3` seeds, `scripts/run_v3_stage1_ablations.py`):**
   - Evaluated `28+` isolated variants (`E0–E10f`) isolating AoI freshness normalization (`C1`), kinematic fusion, `raw_reencode` vs. `EMA` vs. `no_cache`, GRU vs. Residual MLP, value clipping modes (`None`, `fixed`, `std_scaled`), cosine LR, `smooth_urgency`, `expose_risk_to_actor`, `min_k_when_triggered`, and trigger priors (`artifacts/research_suite/v3_ablations/PROGRESS_LOG.md`).
2. **`100K` & `250K` Progression Benchmarks (`budget_100k/`, `budget_250k/`, `evaluation_250k/`):**
   - `101,376` and `250,368` step evaluations comparing `E7b (v3)`, `E10f (v3.1)`, and `E10g (v3.2 Sparse)` against all `7` baselines (`runs_250k/`).
3. **Threshold & Sparsity Calibration (`E10f` `th in [0.24..0.80]` + `E10g` Risk Prior):**
   - Quantified `risk_score` distributions (`medium_N4` median `0.089` vs. `bottleneck_N8` median `0.440`), calibrated `trigger_risk_prior_coef=2.2, ref=0.55`, `comm_entropy_coef=0.002` (`E10g_v32_sparse`), and swept deterministic `trigger_eval_threshold` up to `0.65`.
4. **Complete `500K` Multi-Algorithm Campaign (`500,736` steps × `3` seeds, `evaluation_500k_v3/`):**
   - Completed `500K` training across all `7` baselines (`runs_500k/`) plus `E10f_v31_t024` and `E10g_v32_sparse` (`budget_500k/`).
   - Evaluated all `9` trained models + `Heuristic-A*` across `12` channel regimes (`8` eps × `3` seeds = `24` eps/scenario) and `16` layout/fleet generalization cells (`6` eps × `3` seeds = `18` eps/cell) on both `final.pt` and `best_val.pt`, with paired `t`-tests, Wilcoxon, Cohen's `d`, and Holm-Bonferroni corrections.

---

## 3. Reproducible Commands

```powershell
# 1. Automated backend test suite (79 tests)
.\.venv\Scripts\python.exe -m pytest -q

# 2. Controlled Stage 1 ablations (50k)
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
.\.venv\Scripts\python.exe -u scripts/run_v3_stage1_ablations.py --variants E0_orig_r2c_v2 E7b_gru_stability --seeds 42 101 202 --steps 50000 --summary-name repro_50k.csv

# 3. 500K progression of R2C-MAPPO v3.1 & v3.2 Sparse
.\.venv\Scripts\python.exe -u scripts/run_v3_stage1_ablations.py --variants E10f_v31_t024 E10g_v32_sparse --seeds 42 101 202 --steps 500000 --output-dir artifacts/research_suite/v3_ablations/budget_500k --summary-name repro_500k.csv

# 4. Complete 9-model 500K evaluation (12 channel scenarios + 16 generalization cells + stats)
.\.venv\Scripts\python.exe -u scripts/evaluate_500k_complete.py --checkpoint-kind final --output-dir artifacts/research_suite/evaluation_500k_v3
.\.venv\Scripts\python.exe -u scripts/evaluate_500k_complete.py --checkpoint-kind best_val --output-dir artifacts/research_suite/evaluation_500k_v3
```
