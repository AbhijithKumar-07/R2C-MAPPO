# CommMAPPO — R2C-MAPPO Research Platform

**Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments**  
**Department of Computer Science and Engineering — Indian Institute of Information Technology Ranchi (IIIT Ranchi)**  
**Academic Session:** 2026–2027 · **Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu · **Branch:** `main`

---

## 1. Executive Overview

**R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient Multi-Agent Proximal Policy Optimization*) is a Continuous-Control Centralized Training with Decentralized Execution (CTDE) framework for multi-AMR coordination in procedurally generated, operationally dynamic warehouses over lossy, delayed, and bandwidth-constrained wireless links.

After systematic root-cause diagnosis of the original `R2C-MAPPO v2` implementation (which ranked **7th of 8** at `250K` steps due to normalized stale-cache weight amplification, latent encoder drift, constant-LR critic clipping issues, and uncalibrated risk/threshold gating), we engineered and validated **`R2C-MAPPO v3` / `v3.1` / `v3.2 Sparse`** across **`50K`**, **`100K`**, **`250K`**, and complete **`500K`** multi-seed campaigns (`seeds = [42, 101, 202]`):

- **Rank #1 across all `12` channel & network-stress regimes at `500K` steps (`final.pt`):** **`53.51`** mean return (`53.94 ± 0.53` on `default_ge`, `6.37` mean orders, `54.7` collisions), ahead of `IPPO` (`52.53`), `TarMAC-Style MAPPO` (`49.10`), `MAPPO` (`48.92`), `Dense MAPPO` (`44.49`), `Heuristic-A*` (`43.68`), `IC3Net-Style MAPPO` (`39.46`), `MA-DyRoLT-Style MAPPO` (`37.40`), and `TGN-APC-Style MAPPO` (`26.54`).
- **Extreme communication efficiency (`97.8%–99.3%` fewer messages than `TarMAC` / `Dense`):** `R2C-MAPPO v3.1` averages **`10.7` messages/episode** across all `12` scenarios (`5.5–12.6` msgs/ep; `82.8 ms` AoI; **`0.932` PDR**), retaining **`0.997` PDR** under `256 B/step` bandwidth bottlenecks and **`0.878` PDR** under `combined_stress` (where `Dense` and `TGN-APC` collapse to `0.250–0.464` PDR at `1,440` msgs/ep).
- **Rank #1 across `16` unseen (`layout × fleet size`) generalization cells at `500K`:** **`48.50`** mean return (`7.03` orders, `99.8` collisions, **`9.0` msgs/ep**). On congested unseen **`bottleneck` (`N=8`)**, `R2C-MAPPO v3.1` scales communication up selectively (`1.39` at `N=2` -> `25.56` at `N=8`) to achieve **`40.05` return**, **`10.50` orders**, and the **lowest collisions of any RL policy (`222.6` vs. `257.8` IPPO / `316.7` TarMAC / `357.6` MAPPO / `361.4` Dense)**.
- **Learned stochastic sparsity (`R2C-MAPPO v3.2 Sparse` / `E10g`):** Adding smooth risk urgency (`sigmoid(-min_clear)`) and calibrated risk prior (`coef=2.2, ref=0.55`, `comm_entropy_coef=0.002`) compresses **stochastic** (`deterministic=False`) message traffic directly during training by **-52.3% at `250K`** (`75.8` vs `158.7`) and **-46.1% at `500K`** (`91.7` vs `170.2`) while achieving **`48.70`** peak 3-seed validation return and **`6.67` orders/ep** (`default_ge`, `th=0.60`).

---

## 2. R2C-MAPPO Architecture (`v2 -> v3 -> v3.1 -> v3.2 Sparse`)

R2C-MAPPO integrates five coupled components inside [r2c_mappo.py](backend/app/rl/r2c/r2c_mappo.py):

1. **Component 1 — Temporal Context & Interaction-Risk Estimation** ([temporal_encoder.py](backend/app/rl/r2c/temporal_encoder.py), [risk_estimator.py](backend/app/rl/r2c/risk_estimator.py)):
   - Compact `GRUCell` (`obs_dim=47 -> hidden_dim=64`) tracking partial-observability history `z_i^t`. (Residual MLP alternatives `use_residual_mlp` were benchmarked and confirmed inferior to GRU under multi-seed cosine training.)
   - Deterministic local kinematic risk extraction (`mate_dist`, `TTC`, `min_lidar`, `closure_near`, `own_speed`, `urgency`) + learned risk estimator predicting `(R_i^t, sigma_i^{risk,t})` via auxiliary collision/near-miss BCE/MSE loss.
   - **Audit fix (`smooth_urgency`):** Replaces saturating `1 - clamp(min_clear, 0, 1)` (which clamped `68%–88%` of z-scored negative clearances identically to `1.0`) with monotonic `sigmoid(-min_clear)` when `use_smooth_risk_urgency=True`.
2. **Component 2 — Risk- and Information-Aware Event Trigger** ([event_trigger.py](backend/app/rl/r2c/event_trigger.py)):
   - Bernoulli policy head conditioned on `[z_i^t, R_i^t, sigma_i^{risk,t}, novelty, mean_aoi, mean_unc, mean_link_rel, cooldown_ready]`.
   - Optional calibrated logit prior `logits += risk_prior_coef * (risk_score - risk_prior_ref)` suppresses open-corridor chatter (`risk < 0.55`) while selectively triggering in high-risk bottlenecks, paired with `trigger_eval_threshold` for deterministic deployment.
3. **Component 3 — Reliability-Aware Adaptive Top-K Recipient Router** ([recipient_router.py](backend/app/rl/r2c/recipient_router.py)):
   - Decentralized sender-side scoring over candidate in-range peers using pairwise TTC/distance risk, neighbor AoI need, uncertainty, and causal ACK EWMA reliability (`0` global/future channel leakage).
   - Sequential without-replacement sampling over `K_i^t in {0..K_max}` with vectorized `scatter_` aggregation (boosting rollout FPS from `~102` to `~155–185 fps`) and exact conditional PPO log-probabilities.
4. **Component 4 — Stochastic Communication Channel Simulator** ([channel.py](backend/app/communication/channel.py), [link_model.py](backend/app/communication/link_model.py), [scheduler.py](backend/app/communication/scheduler.py), [metrics.py](backend/app/communication/metrics.py)):
   - Directed per-link Bernoulli and two-state Gilbert-Elliott Markov burst drops, latency queues, finite byte bandwidth caps (`bandwidth_bytes_per_step`), packet queue limits, TTL expiration, and monotonic `seq_num` filtering.
   - Strictly separates sender-attempted resource costs (`lambda_msg`, `lambda_byte`) from exogenous channel/queue drops and reports `PDR = None` (`N/A`) when `attempted_messages == 0`.
5. **Component 5 — AoI-Aware Message Cache & Stale-State Fusion** ([message_cache.py](backend/app/communication/message_cache.py), [stale_state_estimator.py](backend/app/rl/r2c/stale_state_estimator.py)):
   - Receiver-side cache tracking source-timestamp AoI `Delta_ij(t) = t - u_ij` and constant-velocity state propagation with linear uncertainty growth `Sigma_ij(t) = clip(Sigma_0 + Q * Delta_ij(t), 0, 1)`.
   - **Audit fixes (`C1`):**
     - `unnorm_freshness_gate=True`: multiplies normalized attention over cached entries by bounded `fresh_gate = clip(sum(w * w_norm), 0, 1)` so decaying stale packets genuinely attenuate toward zero instead of being renormalized back to `1.0`.
     - `cache_mode="raw_reencode"`: stores compact `12D` sender physical/task/risk state (`raw_feat_dim=12`) alongside payload and re-encodes cached packets through current `R2CMessageEncoder.encode_raw()` weights, eliminating latent-cache drift across PPO updates.
     - `use_kinematic_fusion=True`: appends `8D` constant-velocity predicted relative position/velocity (`kinematic_dim=8`) to `StaleStateContextProjector`, alongside tighter cache decay (`cache_decay_alpha=0.35`, `cache_max_age_steps=5`).
6. **Training Stabilization & Deployment Guards** ([r2c_mappo.py](backend/app/rl/r2c/r2c_mappo.py), [simulation_manager.py](backend/app/core/simulation_manager.py)):
   - `value_clip_mode="std_scaled"` scales critic value trust-region clipping by running return/value scale, paired with `lr_schedule="cosine"` (`lr_min_factor=0.15`), raising `500K` critic explained variance from `0.016–0.085` (fixed clip `v3`) / `0.108` (`v2`) to **`0.695–0.699`**.
   - `SimulationManager.load_checkpoint()` enforces `obs_dim`, `action_dim`, `max_agents`, and centralized `state_dim` parity checks, reporting explicit `checkpoint_status`, `action_source`, and `fallback_active` telemetry.

### Registered `R2CConfig.preset(...)` Variants

| Preset Name | Cache Mode / Freshness | Kinematic Fusion | Value Clip / LR Schedule | Trigger Calibration & Threshold | Primary Strength |
|---|---|---|---|---|---|
| `r2c_mappo` (`v2`, preserved) | `latent`, norm only, `decay=0.25, max_age=10` | No (`0D`) | Off / `constant` | `prior=0.0`, `eth=0.50` | Legacy baseline reproduction |
| `r2c_mappo_v3` (`E7b`) | `raw_reencode`, `unnorm_fg`, `decay=0.35, max_age=5` | Yes (`+8D`) | `fixed ±0.2` / `cosine` | `prior=0.0`, `eth=0.24` | Fast `50K–100K` convergence |
| **`r2c_mappo_v3_1` (`E10f`, Recommended DET)** | `raw_reencode`, `unnorm_fg`, `decay=0.35, max_age=5` | Yes (`+8D`) | **`std_scaled` / `cosine`** | `prior=0.0`, **`eth=0.65`** | **#1 overall `500K` return (`53.51`), `10.7` msgs/ep, `N=8` champion (`40.05`)** |
| **`r2c_mappo_v3_2` (`E10g`, Sparse STO)** | `raw_reencode`, `unnorm_fg`, `decay=0.35, max_age=5` | Yes (`+8D`) | **`std_scaled` / `cosine`** | `smooth_urg=True`, `prior=(2.2, 0.55)`, `comm_ent=0.002`, `eth=0.60` | **Highest `val` (`48.70`) & `orders` (`6.67`); `-46% to -52%` `STO` msgs** |

---

## 3. Empirical Results Across Training Budgets (`50K -> 500K`)

### 3.1 Evolution of `R2C-MAPPO` Across Training Budgets (`default_ge`, 3 Seeds `[42, 101, 202]`, `DET`)

| Budget | `R2C-MAPPO v2` | `R2C-MAPPO v3` (`E7b`) | `R2C-MAPPO v3.1` (`E10f`) | `R2C-MAPPO v3.2 Sparse` (`E10g`) |
|---:|---|---|---|---:|
| **`50K`** | `2.45±2.07` ret, `0.21` ord, `val=6.29` | `18.85±1.43` ret, `2.67` ord, `val=21.60` | `20.33±5.55` ret, `2.75` ord | — |
| **`100K`** | `29.34–29.99` ret (`comparisons.csv`) | `40.36±7.79` ret (`t=0.24`), `41.24–42.72` stress | `39.19±5.84` ret (`t=0.24`), `EV=0.363` | `37.36±5.02` ret, `4.79` ord, `28.2` msgs, `STO=32.73` |
| **`250K`** | `33.09–34.81` ret, `3.71–4.04` ord (`7th/8`) | `38.66±8.38` ret, `4.62` ord, `EV=0.480` | **`50.06±2.07`** ret (`6.08` ord, `t=0.24`; `48.52`, `23.4` msgs @ `t=0.60`) | **`48.78±2.76`** ret (`6.00` ord, **`14.0` msgs**; `STO=42.35`, `75.8` msgs) |
| **`500K`** | *(paused @ 319k s42)* | — | **`53.94±0.53`** ret (**`6.38` ord, `11.4` msgs, `78 ms` AoI @ `t=0.65`**) | **`53.73±4.40`** ret (**`6.67` ord**, `47.3` msgs @ `t=0.60`; `STO=47.63`) |

### 3.2 Complete `500K` Multi-Algorithm Benchmark (`final.pt`, 12 Scenarios + 16 Generalization Cells)

Evaluated identically across `3` seeds `[42, 101, 202]` (`500,736` steps/seed) in [comparisons_500k_final.csv](artifacts/research_suite/evaluation_500k_v3/comparisons_500k_final.csv) and [generalization_500k_final.csv](artifacts/research_suite/evaluation_500k_v3/generalization_500k_final.csv):

| Rank | Algorithm (`500K final.pt`) | 12-Sc Mean Ret | 12-Sc Ord | 12-Sc Coll | 12-Sc Msgs/ep | 12-Sc PDR | 16-Cell Mean Ret / Ord / Msgs | `bottleneck_N8` (Ret / Ord / Coll / Msgs) |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| **1** | **`R2C-MAPPO v3.1 (Ours, th=0.65)`** | **`53.51`** | `6.37` | `54.7` | **`10.7`** | **`0.932`** | **`48.50`** / `7.03` / **`9.0`** | **`40.05` / `10.50` / `222.6` / `25.6`** |
| 2 | `IPPO` (`No Comm`) | `52.53` | `6.12` | **`50.0`** | `0.0` | N/A | `48.28` / `6.92` / `0.0` | `34.27` / `9.39` / `257.8` / `0.0` |
| **3** | **`R2C-MAPPO v3.2 Sparse (Ours, th=0.60)`** | **`51.97`** | **`6.41`** | `67.8` | `44.0` | `0.905` | `48.28` / **`7.04`** / `57.5` | `35.63` / `10.00` / `266.9` / `151.1` |
| 4 | `TarMAC-Style MAPPO` | `49.10` | `6.26` | `69.2` | `478.7` | `0.878` | `44.30` / `6.80` / `600.0` | `29.42` / `9.17` / `316.7` / `960.0` |
| 5 | `MAPPO` (`No Comm`) | `48.92` | `6.21` | `94.3` | `0.0` | N/A | `45.45` / `6.85` / `0.0` | `29.81` / `8.83` / `357.6` / `0.0` |
| 6 | `Dense MAPPO` | `44.49` | `6.29` | `77.0` | `1440.0` | `0.766` | `36.60` / `6.75` / `3000.0` | `12.36` / `8.56` / `361.4` / `6720.0` |
| 7 | `Heuristic-A*` *(non-RL ref)* | `43.68` | `4.62` | `2.4` | `0.0` | N/A | — | — |
| 8 | `IC3Net-Style MAPPO` | `39.46` | `4.75` | `68.7` | `131.7` | `0.878` | `31.72` / `4.66` / `417.5` | `14.94` / `5.61` / `299.7` / `1388.7` |
| 9 | `MA-DyRoLT-Style MAPPO` | `37.40` | `4.45` | `62.6` | `167.6` | `0.896` | `33.78` / `4.86` / `257.1` | `23.09` / `6.83` / `265.3` / `528.3` |
| 10 | `TGN-APC-Style MAPPO` | `26.54` | `3.74` | `54.0` | `1440.0` | `0.766` | `20.04` / `4.06` / `3000.0` | `2.41` / `5.17` / `271.7` / `6720.0` |

### 3.3 Statistical Significance Highlights

- **Stage 1 `v3` (`E7b`) vs. `v2` (`E0`, `stage1_stats.json`):** Beat `v2` on **16/16 unseen generalization cells** in both `DET` (`+9.83`, `p < 1e-6`, Cohen's `d = 2.26`) and `STO` (`+6.50`, `p = 1e-6`, `d = 2.04`), and across all 4 stress scenarios (`+11.30 DET`, `p = 3.1e-5`, `d = 1.95`; `+7.69 STO`, `p = 6.2e-5`, `d = 1.81`).
- **`500K` `v3.1` vs. Communicating Baselines (`statistical_tests_500k_final.json`):** Large effect sizes on `default_ge` over `Dense MAPPO` (`+9.39`, `p = 0.0166`, `d = 4.42`), `MA-DyRoLT` (`+16.39`, `p = 0.0209`, `d = 3.93`), `IC3Net` (`+14.02`, `p = 0.0320`, `d = 3.15`), `MAPPO` (`+5.01`, `p = 0.0329`, `d = 3.10`), `TGN-APC` (`+25.09`, `p = 0.0401`, `d = 2.80`), and `TarMAC` (`+5.55`, `d = 1.00`, `-97.6%` messages).

### 3.4 Bottleneck `N=6` Stress Benchmark (`evaluation_500k_bottleneck/`, Existing `500K` Models)

To test congested multi-AMR coordination beyond unconstrained `medium N=4`, we evaluated all `9` completed `500K` `final.pt` models (`3` seeds × `6` held-out eps) across `7` `bottleneck N=6` regimes in [bottleneck_stress_final.csv](artifacts/research_suite/evaluation_500k_bottleneck/bottleneck_stress_final.csv):

- **`R2C-MAPPO v3.1 (th=0.65)` ranked #1 in ALL `7` `bottleneck N=6` regimes (`42.58–49.89` return):**
  - **`bn_N6_ideal`:** **`43.93 ± 0.42`** (`8.11` orders, `143.8` coll, **`11.2` msgs**) vs `IPPO` (`39.76 ± 4.92`, `165.4` coll), `TarMAC` (`36.12 ± 3.62`, `720.0` msgs), `MAPPO` (`32.83`), `Dense` (`24.73`, `3600.0` msgs).
  - **`bn_N6_bw_256B`:** **`43.84 ± 0.24`** (`11.0` msgs, **`1.000` PDR**) vs `IPPO` (`39.76`), `TarMAC` (`37.54`, `0.500` PDR), `MA-DyRoLT` (`29.50`), `Dense` (`19.34`, `0.100` PDR, `+24.51`, `p = 0.0077`, `holm = 0.0463`, `d = 6.54`), and `TGN-APC` (`10.71`, `0.100` PDR, `+33.13`, `p = 0.0048`, `holm = 0.0333`, `d = 8.34`).
  - **`bn_N6_occluded_ge` / `occluded_stress` (`sensor_range=0.35, lidar_range=0.28`):** **`49.89 ± 1.41`** / **`49.87 ± 1.25`** with **`5.0–6.3` msgs/ep**, ahead of `IPPO` (`47.99`), `TarMAC` (`44.76 / 41.87`), and `Dense` (`29.27 / 30.37`).

### 3.5 Experimental `R2C-MAPPO v4` Findings (`50K` Ablations `E11a–E11f`)

We also designed, implemented, and tested an experimental **`r2c_mappo_v4`** branch ([r2c_mappo_v4_design_and_ablation.md](artifacts/research_suite/reports/r2c_mappo_v4_design_and_ablation.md)) adding `use_e2e_raw_comm_grad`, zero-byte peer waypoint intent (`use_intent_kinematics`), sender-need trigger features (`use_sender_need_trigger`), and a Lagrangian rate controller (`use_lagrangian_rate_constraint`). Across `6` controlled `50K` 3-seed ablations (`E11a–E11f`):
- **Controlled collision-saving proof:** Enabling `3.9–89.2` sparse `STO` msgs/ep cut collisions by **`-28.8%` to `-39.1%`** across every variant relative to `0`-msg `DET` rollouts (`90.4–95.6` vs `134.2–154.8` collisions), and `E11e` (`+intent +E2E grad`) beat matched `E11d` (`+3.29 DET` / `+3.13 STO` return).
- **Why `v3.1` remains the primary champion:** At `50K`, `E10f` (`v3.1`) remained stronger (`19.50 DET`, `20.55 STO`, `74.8` collisions) because decoupled self-supervised `decode_aux` + unpenalized early trigger exploration avoids compressing `gate_probs` below deterministic thresholds (`0.30–0.50`).

---

## 4. Repository Structure

```text
R2C-MAPPO/
├── backend/
│   ├── app/
│   │   ├── envs/              # Headless WarehouseEnv, procedural layouts, A* NavigationGraph, forklifts, closures, 8-ray LiDAR
│   │   ├── communication/     # Directed LinkModel, Bandwidth/Delay Scheduler, ChannelSimulator, AoIMessageCache, ChannelMetrics
│   │   ├── rl/
│   │   │   ├── r2c/           # temporal_encoder, risk_estimator, event_trigger, recipient_router, stale_state_estimator, r2c_mappo
│   │   │   ├── baselines/     # HeuristicAStarPlanner + continuous baseline configs
│   │   │   ├── trainers/      # HeadlessMARLTrainer (cosine LR, vector envs, validation checkpointing)
│   │   │   ├── common/        # ContinuousActor, CentralizedValueCritic, RunningMeanStd, MaskedMultiAgentRolloutBuffer
│   │   │   └── algorithms/    # Legacy discrete-world references
│   │   ├── evaluation/        # 11-scenario robustness & 16-cell generalization evaluator
│   │   ├── core/              # SimulationManager (.pt inference + state_dim guard + heuristic fallback), TrainingManager
│   │   ├── api/               # FastAPI endpoints (/simulation, /training, /experiments, /algorithms)
│   │   └── db/                # SQLAlchemy ORM models & SQLite persistence
│   └── tests/                 # Automated pytest suite (80 tests passing)
├── frontend/                  # Next.js 15 Digital Twin & 500K Analytics UI (/simulation, /analytics, /algorithms, /training)
├── scripts/
│   ├── train.py               # Single-seed headless trainer & --resume-from
│   ├── run_research_suite.py  # End-to-end baseline benchmark & SQLite sync
│   ├── run_v3_stage1_ablations.py  # Controlled Stage 1 / multi-budget v3 ablation runner
│   ├── evaluate_v3_stage1_suite.py # DET/STO stress, 16-cell, and paired statistical tests
│   ├── evaluate_500k_complete.py   # Complete 9-model 500K benchmark & generalization evaluator
│   ├── evaluate_bottleneck_stress.py # Bottleneck N=6 channel & occluded-sensing 500K stress evaluator
│   ├── evaluate_campaign.py   # 250K/500K campaign comparison runner
│   ├── generate_figures.py    # Publication-ready PNG (300 DPI) + PDF figure generator from 500K CSVs
│   └── verify_trained_policy.py    # Checkpoint inference sanity verifier
├── artifacts/research_suite/
│   ├── evaluation_250k/       # 250K baseline + v2 CSVs/JSONs
│   ├── evaluation_500k_v3/    # Complete 500K comparisons (final & best_val), 16-cell gen, paired stats
│   ├── evaluation_500k_bottleneck/ # Bottleneck N=6 stress & occluded-sensing 500K CSVs/stats
│   ├── figures/               # Publication-ready 300 DPI PNG + vector PDF figures (Fig 1 - Fig 4)
│   ├── v3_ablations/          # 50K E0-E11f, 100K/250K/500K progression CSVs & histories, stage1_validation/
│   └── reports/               # Deep diagnosis, full v3 audit, and v4 loophole & ablation reports
└── docs/                      # Architecture, research method, benchmark suite, protocol & reports
```

---

## 5. Verification & Reproduction Commands

- **Automated Test Suite:** `.\.venv\Scripts\python.exe -m pytest -q` -> **`80 passed, 1 warning`** (FastAPI/Starlette deprecation warning).
- **Digital Twin Inference Parity:** `SimulationManager` verified loading `500K` `E10f_v31_t024` and `E10g_v32_sparse` checkpoints with `checkpoint_status="loaded"`, `action_source="neural_actor"`, and `fallback_active=False`, and rejecting mismatched `state_dim` checkpoints gracefully.

```powershell
# 1. Run full backend test suite
.\.venv\Scripts\python.exe -m pytest -q

# 2. Train R2C-MAPPO v3.1 / v3.2 Sparse headlessly (set OMP_NUM_THREADS=2 for multi-worker CPU stability)
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
.\.venv\Scripts\python.exe -u scripts/run_v3_stage1_ablations.py --variants E10f_v31_t024 E10g_v32_sparse --seeds 42 101 202 --steps 500000 --output-dir artifacts/research_suite/v3_ablations/budget_500k --summary-name repro_500k.csv

# 3. Run complete 500K benchmark (all 7 baselines + R2C v3.1 & v3.2 + Heuristic-A*)
.\.venv\Scripts\python.exe -u scripts/evaluate_500k_complete.py --checkpoint-kind final --output-dir artifacts/research_suite/evaluation_500k_v3

# 4. Generate publication-ready 300 DPI PNG + vector PDF figures
.\.venv\Scripts\python.exe scripts/generate_figures.py

# 5. Launch Backend FastAPI + Next.js 15 Digital Twin & Analytics UI
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000
cd frontend; npm run build; npm run start -- -p 3000
```

---

## 6. Documentation Map & Limitations

- **Primary Technical Reports:** [Full Architecture Audit & 500K Report](artifacts/research_suite/reports/r2c_mappo_full_architecture_audit_and_improvement.md) · [Architecture](docs/ARCHITECTURE.md) · [Research Method](docs/RESEARCH_METHOD.md) · [Benchmarks](docs/BENCHMARKS.md) · [Experiment Protocol](docs/EXPERIMENT_PROTOCOL.md) · [Publication Tables](docs/RESEARCH_PAPER_RESULTS.md) · [Implementation Status](docs/IMPLEMENTATION_STATUS.md) · [Project Progress](PROJECT_PROGRESS.md)
- **Known Scope Boundaries:**
  1. Channel impairments (Gilbert-Elliott bursts, delay queues, byte bandwidth caps) are discrete-time synthetic abstractions rather than physical RF propagation models.
  2. All experiments run in the continuous 2D kinematic warehouse simulator without physical AMR hardware deployment.
  3. Episode truncation at `max_steps=120` marks `dones_batch=1.0` (`wrappers.py`) identically across all `8` RL algorithms for strict baseline parity.
  4. `IC3Net-Style`, `TarMAC-Style`, `TGN-APC-Style`, and `MA-DyRoLT-Style` are unified continuous-control CTDE adaptations sharing `ContinuousActor` and `WarehouseEnv`.
