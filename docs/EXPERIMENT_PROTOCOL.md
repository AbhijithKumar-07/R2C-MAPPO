# Experimental Protocol (`EXPERIMENT_PROTOCOL.md`)

**Umbrella Repository:** `CommMAPPO`  
**Proposed Algorithm:** `R2C-MAPPO`

---

## 1. Seed Splits & Reproducibility Controls

To prevent train/test layout leakage:
- **Training layout seeds:** `TRAIN_LAYOUT_SEEDS` (`1000..2999`)
- **Validation layout seeds (checkpoint selection only):** `VAL_LAYOUT_SEEDS` (`5000..5499`)
- **Held-out test layout seeds (final evaluation only):** `TEST_LAYOUT_SEEDS` (`6000..6499`)

Every training run persists `run_config.json` (SHA-256 config hash, PyTorch version, warehouse/channel/R2C hyperparameters), `train_history.json`, `latest.pt`, and validation-selected `best_val.pt` (including `RunningMeanStd` normalizer state).

---

## 2. Environment & Channel Matrix

- **Warehouse Presets:** `small`, `medium`, `large`, `bottleneck` (procedural racks, aisles, pickup stations, delivery docks, charging bays, layout-derived A* `NavigationGraph`).
- **Dynamic Operations:** Moving forklifts along derived aisles, scheduled temporary aisle closures, stochastic order arrivals with priorities/due steps, loading/unloading timers, and variable active fleet sizes $N \in \{2, 4, 6, 8\}$.
- **Network Stress Scenarios (`evaluation/suite.py`):**
  1. `ideal`: 0% loss, 0 ms delay, unlimited bandwidth
  2. `loss_5pct`, `loss_10pct`, `loss_20pct`, `loss_30pct`: Bernoulli packet drop sweep
  3. `delay_50ms`, `delay_100ms`, `delay_200ms`: Deterministic transmission latency sweep (1, 2, 4 steps at 50 ms/step)
  4. `burst_ge`: Gilbert-Elliott two-state Markov burst failures (`p_GB=0.08, p_BG=0.25, drop_G=0.02, drop_B=0.70`)
  5. `bw_limited_256B`: Finite bandwidth `256` bytes/step + `queue_capacity=16`
  6. `combined_stress`: Combined 15% loss + variable 50/100 ms delay + 512 B/step bandwidth + limited range `1.2`

---

## 3. Ablation Ladder & Component Removal

Configured purely via `R2CConfig` flags in `scripts/run_ablation.py`:
- **Cumulative Ladder:** `A0_mappo_no_comm` -> `A1_dense_mappo` -> `A2_event_trigger` -> `A3_plus_risk_temporal` -> `A4_plus_adaptive_topk` -> `A5_plus_cache_only` -> `A6_full_r2c_mappo`
- **Component-Removal Ablations:** `R1_no_risk`, `R2_fixed_top1`, `R3_no_link_rel`, `R4_no_aoi_pred`

---

## 4. Reproducible Commands

```powershell
# 1. Verify tests
.\.venv\Scripts\python.exe -m pytest backend/tests -v

# 2. Generate and validate procedural layouts
.\.venv\Scripts\python.exe scripts/generate_layouts.py --preset medium --count 20

# 3. Single training run (Stage 1: 100k, Stage 2 resume: 250k)
.\.venv\Scripts\python.exe scripts/train.py --algorithm r2c_mappo --seed 42 --steps 100000 --num-envs 12 --rollout-steps 128 --max-steps 120 --device cpu

# 4. Multi-seed benchmark & robustness suite (syncs to SQLite for /analytics)
.\.venv\Scripts\python.exe scripts/run_research_suite.py --seeds 42 101 202 --steps 101376 --num-envs 12 --max-steps 120 --eval-episodes 8 --device cpu --sync-db

# 5. Component ablation study
.\.venv\Scripts\python.exe scripts/run_ablation.py --seeds 42 101 --steps 50000 --num-envs 12 --rollout-steps 128 --eval-episodes 8 --device cpu
```
