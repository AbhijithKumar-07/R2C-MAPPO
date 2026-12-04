# Extended Training Report (`EXTENDED_TRAINING_REPORT.md`)

**Date:** 2026-12-03  
**Phase:** Phase 3 (Hardware & Throughput) + Phase 4 (Higher-Budget Neural-Network Training)

> **Historical Snapshot (`R2C-MAPPO v2`, `100K` Stage 1 & Single-Seed `250K`):** This report preserves the original `101,376`-step Stage 1 hardware benchmark and `seed=42` `250K` extension of `R2C-MAPPO v2`. For the subsequent `R2C-MAPPO v3 / v3.1 / v3.2 Sparse` architectural fixes and the complete **9-model × 3-seed `500,736`-step benchmark**, see [README.md](../README.md), [RESEARCH_PAPER_RESULTS.md](RESEARCH_PAPER_RESULTS.md), and [r2c_mappo_full_architecture_audit_and_improvement.md](../artifacts/research_suite/reports/r2c_mappo_full_architecture_audit_and_improvement.md).

---

## 1. Hardware & Execution Environment (Phase 3)

| Resource | Specification / Observed Output |
| :--- | :--- |
| **OS / Python** | Windows · Python `3.12.5` (`.venv`) |
| **PyTorch** | `2.6.0+cu124` (`torch.cuda.is_available() == True`) |
| **GPU** | `NVIDIA GeForce RTX 3070 Ti Laptop GPU` (8,192 MiB VRAM) |
| **CPU** | `12th Gen Intel(R) Core(TM) i7-12650H` (10 cores / 16 threads) |
| **RAM** | `15.71 GB` |

### CPU vs. CUDA Throughput Benchmark (`WarehouseEnv` + `R2CMAPPOPolicy`)

- `device=cpu, num_envs=12, rollout_steps=128`: **148.5 env steps/sec** (~11.2 min per 100k steps single-job; ~10–16 min/run when 2–3 jobs share CPU cores with `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).
- `device=cpu, num_envs=8, rollout_steps=128`: **125.0 env steps/sec**.
- `device=cuda, num_envs=8, rollout_steps=128`: **97.5 env steps/sec**.

Because `WarehouseEnv` executes procedural A\* pathfinding, kinematics, and 8-ray LiDAR on CPU in pure Python/NumPy and `R2CMAPPOPolicy` runs compact per-step actor/router inference (`~50k` parameters over `12 × 8` slots), CPU rollouts avoid per-step host↔device PCIe transfers and run **1.52× faster** than CUDA here. All extended runs therefore used vectorized CPU execution (`--num-envs 12 --rollout-steps 128 --device cpu`).

---

## 2. Stage 1 Training: All 8 Algorithms × 3 Seeds (`101,376` Steps/Seed)

All 24 runs used identical training configuration:
- `--steps 100000` (`66` PPO updates × `12` envs × `128` rollout steps = **`101,376` environment steps/seed**)
- `--max-steps 120`, `--fleet-counts 2 4 6`, `--layout-preset medium`, `--channel-mode gilbert_elliott`, `--delay-ms 0 50`, `--bandwidth 1024`, `--eval-interval 8` (`VAL_LAYOUT_SEEDS` validation checkpoints)
- Seeds: `42`, `101`, `202`

| Algorithm | Seed | Steps | Best Val Return | Val Update | Best Val Orders | Final Train Return | Final Train Orders | Final Msgs/Ep | Final Gate Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ippo` | 42 | 101,376 | 38.615 | 64 | 3.50 | 25.92 | 2.55 | 0.0 | 0.000 |
| `ippo` | 101 | 101,376 | 41.392 | 56 | 4.17 | 20.04 | 2.40 | 0.0 | 0.000 |
| `ippo` | 202 | 101,376 | 41.928 | 64 | 3.83 | 32.06 | 3.25 | 0.0 | 0.000 |
| `mappo` | 42 | 101,376 | 33.619 | 66 | 3.67 | 22.94 | 2.55 | 0.0 | 0.000 |
| `mappo` | 101 | 101,376 | 40.106 | 66 | 3.83 | 22.91 | 2.55 | 0.0 | 0.000 |
| `mappo` | 202 | 101,376 | 37.748 | 66 | 3.83 | 27.12 | 3.15 | 0.0 | 0.000 |
| `dense_mappo` | 42 | 101,376 | 27.168 | 64 | 3.50 | 23.78 | 3.10 | 1512.0 | 1.000 |
| `dense_mappo` | 101 | 101,376 | 25.414 | 64 | 3.33 | 10.11 | 2.25 | 1500.0 | 1.000 |
| `dense_mappo` | 202 | 101,376 | 17.569 | 64 | 2.50 | 12.82 | 1.95 | 1836.0 | 1.000 |
| `ic3net_mappo` | 42 | 101,376 | 33.605 | 64 | 2.83 | 24.71 | 2.35 | 423.5 | 0.278 |
| `ic3net_mappo` | 101 | 101,376 | 17.412 | 64 | 1.17 | 14.85 | 1.10 | 210.3 | 0.157 |
| `ic3net_mappo` | 202 | 101,376 | 27.610 | 64 | 2.67 | 27.58 | 2.85 | 297.5 | 0.156 |
| `tarmac_mappo` | 42 | 101,376 | 35.325 | 64 | 3.50 | 18.22 | 1.90 | 456.0 | 1.000 |
| `tarmac_mappo` | 101 | 101,376 | 40.112 | 66 | 4.17 | 22.24 | 2.70 | 444.0 | 1.000 |
| `tarmac_mappo` | 202 | 101,376 | 39.547 | 66 | 4.00 | 25.34 | 3.40 | 492.0 | 1.000 |
| `tgn_apc_mappo` | 42 | 101,376 | 22.706 | 66 | 2.50 | 15.37 | 1.75 | 1512.0 | 1.000 |
| `tgn_apc_mappo` | 101 | 101,376 | 17.663 | 64 | 1.83 | 10.02 | 1.30 | 1500.0 | 1.000 |
| `tgn_apc_mappo` | 202 | 101,376 | 14.959 | 56 | 1.67 | 9.73 | 1.60 | 1836.0 | 1.000 |
| `ma_dyrolt_mappo` | 42 | 101,376 | 33.090 | 64 | 3.00 | 20.38 | 1.95 | 181.2 | 0.218 |
| `ma_dyrolt_mappo` | 101 | 101,376 | 15.721 | 48 | 1.17 | 10.91 | 0.70 | 273.8 | 0.325 |
| `ma_dyrolt_mappo` | 202 | 101,376 | 35.304 | 56 | 2.83 | 27.90 | 3.25 | 249.8 | 0.279 |
| `r2c_mappo` | 42 | 101,376 | **29.197** | 64 | **3.00** | 20.22 | 2.05 | 142.4 | 0.271 |
| `r2c_mappo` | 101 | 101,376 | **32.637** | 66 | **3.17** | 16.06 | 1.40 | 72.2 | 0.245 |
| `r2c_mappo` | 202 | 101,376 | **25.800** | 64 | **2.50** | 21.70 | 2.10 | 79.3 | 0.216 |

### Key Stage 1 Observations

1. **Pilot vs. Post-Fix 100k Transformation:**
   - Pre-fix 8k `r2c_mappo` achieved `-11.03` return, `0.00` orders, and suffered 2/3 seed gate collapse.
   - Post-fix 100k `r2c_mappo` succeeded across **3/3 seeds** (`29.20, 32.64, 25.80` validation return; `2.50–3.17` validation orders; `0.216–0.271` gate probability; zero gate collapse).
2. **Learning Curve Trajectory at 100k:**
   - Single-head baselines (`ippo`, `mappo`) and fixed Top-1 (`tarmac_mappo`) reach higher 100k returns earlier (`33.6–41.9` val return) because they have fewer coupled communication/prediction modules and no variable-rate trigger penalty (`lambda_msg = 0.018`).
   - `r2c_mappo` and `mappo` were still improving monotonically around updates `56–66`, directly justifying a **Stage 2 250k** extension per Section 4.3 of the protocol.

---

## 3. Stage 2 Progressive Extension: `r2c_mappo` to `250,368` Steps (`seed=42`)

Resumed `r2c_mappo` `seed=42` from `artifacts/research_suite/runs/r2c_mappo/seed_42/checkpoints/latest.pt` into `artifacts/extended_250k/r2c_mappo_s42` (`updates 67..163`, `+1226.35s` extension wall time, ending at `250,368` environment steps).

- **Best Validation Return (`best_val.pt`):** **`36.255`** at update `120` (`184,320` steps, `val_orders = 3.33`), up **+7.058 (+24.2%)** from `29.197` at 100k.
- **Final Training Windows (Updates `150–163`, Steps `230k–250k`):**
  - Episode returns: `26.78–37.05` (update `163`: **`37.05` return, `3.90` orders/ep, `119.8` msgs/ep**; peak training order rate `4.20` at update `133`).
  - Gate probability remained balanced at **`0.271`**, and held-out `N=4` order throughput rose from **`3.88–4.38`** (100k) to **`4.38–4.75` orders/ep** (250k), matching `Heuristic-A*` (`4.625` orders/ep).

---

## 4. Saved Checkpoint Inventory Verification

- **Stage 1 (`artifacts/research_suite/runs/<alg>/seed_<seed>/checkpoints/best_val.pt`):** Verified `24 / 24` checkpoints present and readable (`8` algorithms × `3` seeds).
- **Stage 2 (`artifacts/extended_250k/r2c_mappo_s42/checkpoints/`):** Verified `best_val.pt` (`step=184,320`, `obs_rms_count=724,320.0`) and `latest.pt` (`step=250,368`).
- **Component Ablation (`artifacts/ablation/<variant>/seed_<seed>/checkpoints/`):** Verified `22 / 22` checkpoints (`11` variants × `2` seeds × `50,688` steps).
