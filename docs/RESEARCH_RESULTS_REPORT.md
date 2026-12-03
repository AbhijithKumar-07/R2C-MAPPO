# R2C-MAPPO Research Results Report (`RESEARCH_RESULTS_REPORT.md`)

**Project:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments  
**Repository Umbrella:** `CommMAPPO`  
**Proposed Algorithm:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient MAPPO*)  
**Updated:** 2026-12-03 (Phases 2–7 Complete: 100k Multi-Seed Suite, 250k Stage 2 Extension & 50k Ablation Validated)

---

## 1. Execution Status Distinction

- **Implemented & Verified via Automated Tests & Live API (`pytest backend/tests -v`, Next.js build, `verify_trained_policy.py`):**
  - Procedural warehouse generator & connectivity validator (`small`, `medium`, `large`, `bottleneck`, 400+ verified seeds).
  - Headless continuous-control `WarehouseEnv` with dynamic forklifts, temporary aisle closures, stochastic orders, variable fleet sizes ($N \in \{2, 4, 6, 8\}$), and 8-ray LiDAR vs. racks/walls/peers.
  - Directed stochastic channel simulator (Bernoulli, Gilbert-Elliott bursts, latency queues, finite byte bandwidth, TTL expiry, causal ACK feedback).
  - Source-timestamp AoI message cache & constant-velocity stale-state predictor with covariance growth.
  - Integrated five-component `R2CMAPPOPolicy` and 7 continuous-control baselines (`ippo`, `mappo`, `dense_mappo`, `ic3net_mappo`, `tarmac_mappo`, `tgn_apc_mappo`, `ma_dyrolt_mappo`) plus `HeuristicAStarPlanner`.
  - Verified trained `.pt` checkpoint inference in `SimulationManager` with explicit `action_source` and fallback labeling.
- **Completed Extended Experiments (Post-Fix Measured Data):**
  - **100k Multi-Seed Benchmark & Robustness Suite** ([research_results.json](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/research_suite/research_results.json), [comparisons.csv](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/research_suite/comparisons.csv), [generalization.csv](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/research_suite/generalization.csv)): All `8` algorithms × `3` seeds `[42, 101, 202]`, **`101,376` actual training steps/seed**, `8` held-out test episodes × `11` channel conditions + `16` layout/fleet generalization configurations.
  - **Stage 2 250k `r2c_mappo` Extension** ([evaluation_summary.csv](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/extended_250k/evaluation_summary.csv)): `r2c_mappo` `seed=42` extended to **`250,368` steps** (`best_val_return=36.255`), reaching `4.38–4.75` orders/ep at `N=4` and `7.13` orders/ep at `N=8`.
  - **50k Component Ablation Study** ([ablation_summary.csv](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/ablation/ablation_summary.csv)): `11` variants × `2` seeds `[42, 101]`, **`50,688` actual training steps/seed**.
- **Archived Historical Pilot Snapshot:**
  - Pre-fix `8,192`-step benchmark and `6,144`-step ablation artifacts are archived in `artifacts/research_suite_pilot_8k/` and `artifacts/ablation_pilot_6k/` and analyzed in Sections 2–3 below.

*(See [EXTENDED_TRAINING_REPORT.md](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/docs/EXTENDED_TRAINING_REPORT.md) and [FINAL_EXPERIMENTAL_VALIDATION.md](file:///C:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/docs/FINAL_EXPERIMENTAL_VALIDATION.md) for the complete 100k, 250k, and 50k ablation quantitative tables and statistical comparisons.)*

---

## 2. Phase 2 Pilot Audit: Discovered Issues & Technical Fixes

Direct inspection of `artifacts/research_suite/research_results.json`, `artifacts/ablation/*/seed_*/train_history.json`, and the RL/channel implementation uncovered six concrete issues in the pilot pipeline:

1. **Metadata vs. Actual Step-Count Discrepancy:**
   - `research_results.json` recorded `"train_steps_per_seed": 20000` in `meta`, whereas every learning curve in `learning_curves` ended at `env_steps = 8192` (because `--eval-only` populated `meta` from the CLI default `--steps 20000`).
2. **Packet Delivery Ratio (PDR) Inflated to `1.000` Under Zero Transmissions:**
   - `ChannelMetrics.packet_delivery_ratio` (`backend/app/communication/metrics.py`) returned `1.0` when `attempted_messages == 0`.
   - Across `research_results.json`, **33 comparison rows** (`Heuristic-A*`, `IPPO`, and `MAPPO (No Comm)` across 11 scenarios) and ablation variants `A0_mappo_no_comm` and `R1_no_risk` reported `PDR = 1.000` despite `attempted_msgs = 0.0`.
   - **Fix:** `ChannelMetrics.packet_delivery_ratio` now returns `None` (`N/A` / undefined) when `attempted_messages == 0`, and `ChannelMetrics` additionally tracks `in_queue_messages` and `bandwidth_deferred_events`. `evaluation/suite.py` aggregates `pdr_stats` strictly over episodes with `attempted_messages > 0`.
3. **Deterministic Communication-Gate Collapse (`A6_full_r2c_mappo` vs `A5_plus_cache_only`):**
   - In `A6_full_r2c_mappo`, `seed_42` reported `val_attempted_msgs = 0.0` at updates 16 and 24 (`seed_101`: `4.5` and `2.25` msgs), yielding `0.5 ± 0.7` msgs/ep in final evaluation (`-12.71` return), whereas `A5_plus_cache_only` (`seed_101`) retained `90.25` msgs at update 24 (`27.6` msgs/ep overall, `-4.43` return, `0.25` orders).
   - In `research_results.json` (`8,192` steps), **2 of 3 `r2c_mappo` seeds** (`val_msgs = [0.0, 0.0, 60.25]`), **2 of 3 `ic3net_mappo` seeds** (`[0.0, 149.5, 0.0]`), and **1 of 3 `ma_dyrolt_mappo` seeds** (`[0.0, 487.0, 597.5]`) collapsed to zero messages under deterministic evaluation.
   - **Root Causes Found in Code:**
     - (a) `RiskInfoEventTrigger` initialized its output bias to `init_bias = -0.2` ($\sigma(-0.2) = 0.450 < 0.50$), immediately suppressing **all** deterministic transmissions (`probs >= 0.5`) at initialization before the actor learned to use `comm_context`. Because communication incurs immediate cost (`-0.018` per message) while unlearned messages carry random content, PPO pushed gate probabilities further down toward zero.
     - (b) `R2CMessageEncoder` was **never invoked inside `train_step()`** (it only ran under `torch.no_grad()` during rollout collection), leaving `message_encoder` weights frozen at random initialization (0 gradient).
     - (c) `ReliabilityAwareAdaptiveRouter` (`K` and `recipient_slots`) was updated with PPO advantages even on steps where `gate_decisions == 0` (no packet was sent), injecting noise into routing gradients.
     - (d) `A5_plus_cache_only` and `R4_no_aoi_pred` in `scripts/run_ablation.py` shared identical effective overrides (`use_aoi_features=False, use_stale_prediction=False` with `use_message_cache=True`), producing duplicate rows (`-4.4308`).
   - **Fixes Applied:**
     - Added training-only auxiliary kinematic/intent/risk reconstruction loss (`lambda_msg_aux = 0.05`) on `R2CMessageEncoder` inside `R2CMAPPOPolicy.train_step()` so transmitted messages carry learned task-relevant semantics.
     - Masked adaptive-$K$ and recipient PPO updates by `gate_decisions` when `use_event_trigger=True`.
     - Raised `RiskInfoEventTrigger` `init_bias` to `0.35` ($\sigma(0.35) = 0.587$) and `comm_entropy_coef` to `0.015` so exploration persists long enough for useful communication to emerge before cost pruning.
4. **GRU Rollout Buffer Hidden-State Off-by-One Bug (`HeadlessMARLTrainer`):**
   - `r2c_trainer.py` mutated `hidden_b` with `next_hidden` (or `0.0` on episode reset) *before* inserting `hidden_states=hidden_b` into `MaskedMultiAgentRolloutBuffer`, causing PPO updates to evaluate `temporal_encoder(obs_t, h_t)` instead of `temporal_encoder(obs_t, h_{t-1})`. Fixed by saving `step_input_hidden = hidden_b.copy()` prior to updating `hidden_b` and resetting `prev_obs_b` cleanly on episode resets.
5. **Rollout-Phase Aliasing in Logged Training Message Counts:**
   - Pilot `train_history.json` read `ch.metrics` at rollout boundaries (`64` steps) rather than episode boundaries (`120` steps), causing alternating high/low `mean_attempted_msgs` (e.g., `91.0 -> 6.5 -> 87.5 -> 29.5 -> 110.0`). Fixed `r2c_trainer.py` to record completed-episode channel metrics before reset.
6. **Learning Evidence Check (Pilot 8,192-step runs):**
   - Across pilot runs, `risk_loss` decreased (`0.736 -> 0.267`), `mean_return` improved slightly (`-4.91 -> -3.50` per rollout window), and `actor`/`critic` weights updated, but **RL policies achieved near-zero order completion (`0.00–0.17` orders/ep vs `2.50` for `Heuristic-A*`) and high collision counts (`107–212` vs `60.5`)** due to the 8,192-step budget and the bugs above.

---

## 3. Pilot Quantitative Snapshot (Historical Reference — Pre-Fix, 8,192 Steps, 3 Seeds)

Evaluated on `medium` procedural layouts (`TEST_LAYOUT_SEEDS`, `max_steps=120`, `N=4` AMRs, `80` bytes/packet). Note: zero-message rows previously logged `PDR = 1.000` and are corrected below to `N/A`.

| Model | Return (Mean ± 95% CI) | Orders | Collisions | Attempted Msgs | PDR (Corrected) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Heuristic-A\*** (non-learning ref.) | `25.43 ± 22.21` | `2.50` | `60.50` | `0.0` | `N/A (0 msgs)` |
| **IPPO** | `-7.63 ± 3.53` | `0.00` | `134.50` | `0.0` | `N/A (0 msgs)` |
| **MAPPO (No Comm)** | `-7.32 ± 2.50` | `0.08` | `158.67` | `0.0` | `N/A (0 msgs)` |
| **Dense MAPPO** | `-16.47 ± 1.37` | `0.00` | `153.42` | `1440.0` | `1.000` |
| **IC3Net-Style MAPPO** | `-10.65 ± 3.25` | `0.00` | `171.83` | `180.5` | `1.000` |
| **TarMAC-Style MAPPO** | `-8.51 ± 1.85` | `0.00` | `107.25` | `480.0` | `1.000` |
| **TGN-APC-Style MAPPO** | `-16.72 ± 2.44` | `0.17` | `212.50` | `1440.0` | `1.000` |
| **MA-DyRoLT-Style MAPPO** | `-10.05 ± 5.28` | `0.08` | `194.08` | `334.3` | `1.000` |
| **R2C-MAPPO (Pilot, Pre-Fix)** | `-11.03 ± 2.98` | `0.00` | `179.17` | `33.7` | `1.000` |

### Pilot Component Ablation Snapshot (Pre-Fix, 6,144 Steps, 2 Seeds)

| Variant | Return (Mean ± Std) | Orders | Collisions | Attempted Msgs | PDR (Corrected) | Mean AoI (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_mappo_no_comm` | `-7.84 ± 2.49` | `0.00` | `130.25` | `0.0` | `N/A` | `0.0` |
| `A1_dense_mappo` | `-17.14 ± 1.12` | `0.00` | `164.88` | `1440.0` | `0.878` | `81.5` |
| `A2_event_trigger` | `-9.30 ± 2.72` | `0.00` | `124.38` | `391.5` | `0.880` | `89.0` |
| `A4_plus_adaptive_topk` | `-8.02 ± 2.11` | `0.00` | `157.13` | `1.8` | `0.969` | `27.1` |
| `A5_plus_cache_only` *(same flags as R4)* | `-4.43 ± 2.88` | `0.25` | `118.25` | `27.6` | `0.976` | `107.0` |
| `A6_full_r2c_mappo` *(pre-fix gate collapse)* | `-12.71 ± 1.51` | `0.00` | `157.25` | `0.5` | `0.969` | `36.2` |
| `R1_no_risk` | `-12.69 ± 0.38` | `0.00` | `226.88` | `0.0` | `N/A` | `0.0` |
| `R2_fixed_top1` | `-8.61 ± 3.24` | `0.25` | `166.88` | `153.5` | `0.934` | `80.2` |

---

## 4. Hardware Readiness & Throughput Assessment (Phase 3)

- **CPU:** 12th Gen Intel Core i7-12650H (10 cores / 16 logical threads)
- **System RAM:** 15.71 GB
- **GPU:** NVIDIA GeForce RTX 3070 Ti Laptop GPU (8,192 MiB VRAM, Driver 610.62)
- **PyTorch / CUDA:** `torch 2.6.0+cu124`, `torch.cuda.is_available() == True`
- **Empirical Throughput Benchmark (`WarehouseEnv` + `R2CMAPPOPolicy`):**
  - `device=cpu, num_envs=12, rollout_steps=128`: **148.5 env steps/sec** (~11.2 min per 100,000 steps)
  - `device=cpu, num_envs=8, rollout_steps=128`: **125.0 env steps/sec**
  - `device=cuda, num_envs=8, rollout_steps=128`: **97.5 env steps/sec**
  - *Diagnosis:* Because `WarehouseEnv` runs pure Python/NumPy kinematics/LiDAR/A* on CPU and the compact R2C policy (`~50k` params) runs per-step rollout inference on small `(8..12) × 8` tensors, CPU execution avoids per-step CPU↔GPU transfer overhead and achieves **1.52× higher throughput** than CUDA for vectorized rollouts. Extended training therefore uses CPU vectorized rollouts (`num_envs=12, rollout_steps=128`) while GPU CUDA remains verified and available for larger-batch workloads.
