# R2C-MAPPO Research Results Report (`RESEARCH_RESULTS_REPORT.md`)

**Project:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments  
**Repository Umbrella:** `CommMAPPO`  
**Proposed Algorithm:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient MAPPO*)  
**Report Date:** 2026-12-03

---

## 1. Execution Status Distinction

- **Implemented & Verified via Tests (72/72 backend tests, 0 TS errors, clean Next.js build):**
  - Procedural warehouse generator & connectivity validator (`small`, `medium`, `large`, `bottleneck`, 400+ verified seeds).
  - Headless continuous-control `WarehouseEnv` with dynamic forklifts, temporary aisle closures, stochastic orders, variable fleet sizes ($N \in \{2, 4, 6, 8\}$), and 8-ray LiDAR vs. racks/walls/peers.
  - Directed stochastic channel simulator (Bernoulli, Gilbert-Elliott bursts, latency queues, finite byte bandwidth, TTL expiry, causal ACK feedback).
  - Source-timestamp AoI message cache & constant-velocity stale-state predictor with covariance growth.
  - Integrated five-component `R2CMAPPOPolicy` and 7 continuous-control baselines (`ippo`, `mappo`, `dense_mappo`, `ic3net_mappo`, `tarmac_mappo`, `tgn_apc_mappo`, `ma_dyrolt_mappo`) plus `HeuristicAStarPlanner`.
  - Checkpointed inference & persisted analytics API/UI integration.
- **Completed Pilot Experiments (Actual Measured Data):**
  - **Multi-Seed Benchmark & Robustness Suite** (`scripts/run_research_suite.py`, `3` seeds `[42, 101, 202]`, `8,192` training steps/seed, `4` held-out test episodes × `11` channel conditions + `12` layout/fleet generalization configurations). Results persisted in [research_results.json](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/artifacts/research_suite/research_results.json).
  - **Component Ablation Study** (`scripts/run_ablation.py`, `2` seeds `[42, 101]`, `6,144` training steps/seed under Gilbert-Elliott bursts + variable 0/50/100 ms delay). Results persisted in [ablation_summary.csv](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/artifacts/ablation/ablation_summary.csv).
- **Not Yet Obtained (Planned Extended Compute):**
  - High-budget convergence training ($100,000$–$1,000,000+$ environment steps across $5$–$10$ seeds on GPU) required for full multi-order RL navigation convergence beyond the CPU pilot budget.

---

## 2. Quantitative Model Comparisons (Held-Out Test Layouts, 3 Seeds)

Evaluated on `medium` procedural layouts (`TEST_LAYOUT_SEEDS`, `max_steps=120`, `N=4` AMRs, `48`+`32` = `80` bytes/packet).

### 2.1 Ideal Channel (`0%` drop, `0 ms` delay, unlimited bandwidth)

| Model | Return (Mean ± 95% CI) | Orders | Collisions | Attempted Msgs | Attempted Bytes | PDR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heuristic-A\*** (non-learning ref.) | `25.43 ± 22.21` | `2.50` | `60.50` | `0.0` | `0` | `1.000` |
| **IPPO** | `-7.63 ± 3.53` | `0.00` | `134.50` | `0.0` | `0` | `1.000` |
| **MAPPO (No Comm)** | `-7.32 ± 2.50` | `0.08` | `158.67` | `0.0` | `0` | `1.000` |
| **Dense MAPPO** | `-16.47 ± 1.37` | `0.00` | `153.42` | `1440.0` | `115,200` | `1.000` |
| **IC3Net-Style MAPPO** | `-10.65 ± 3.25` | `0.00` | `171.83` | `180.5` | `14,440` | `1.000` |
| **TarMAC-Style MAPPO** | `-8.51 ± 1.85` | `0.00` | `107.25` | `480.0` | `38,400` | `1.000` |
| **TGN-APC-Style MAPPO** | `-16.72 ± 2.44` | `0.17` | `212.50` | `1440.0` | `115,200` | `1.000` |
| **MA-DyRoLT-Style MAPPO** | `-10.05 ± 5.28` | `0.08` | `194.08` | `334.3` | `26,747` | `1.000` |
| **R2C-MAPPO (Ours)** | `-11.03 ± 2.98` | `0.00` | `179.17` | **`33.7`** | **`2,693`** | `1.000` |

### 2.2 Communication Reliability Under Network Impairments

| Model | `loss_20pct` (Return / PDR) | `delay_200ms` (Return / PDR) | `burst_ge` (Return / PDR) | `bw_limited_256B` (Return / PDR) | `combined_stress` (Return / PDR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense MAPPO** | `-16.12` / `0.807` | `-15.07` / `0.519` | `-14.80` / `0.831` | `-16.87` / `0.250` | `-15.97` / `0.394` |
| **IC3Net-Style MAPPO** | `-10.49` / `0.935` | `-11.21` / `0.960` | `-10.29` / `0.945` | `-11.07` / `0.845` | `-10.31` / `0.787` |
| **TarMAC-Style MAPPO** | `-7.71` / `0.805` | `-7.65` / `0.967` | `-7.37` / `0.827` | `-7.57` / `0.750` | `-7.23` / `0.775` |
| **TGN-APC-Style MAPPO** | `-15.24` / `0.807` | `-14.98` / `0.519` | `-15.38` / `0.831` | `-17.05` / `0.250` | `-16.41` / `0.436` |
| **MA-DyRoLT-Style MAPPO** | `-9.91` / `0.870` | `-10.13` / `0.951` | `-9.62` / `0.890` | `-10.52` / `0.748` | `-9.41` / `0.838` |
| **R2C-MAPPO (Ours)** | `-11.36` / **`0.875`** | `-10.36` / **`1.000`** | `-10.37` / **`0.926`** | `-10.90` / **`1.000`** | `-11.24` / **`0.830`** |

**Key Observations:**
1. **97.7% Traffic Reduction & Congestion Immunity:** `R2C-MAPPO` attempts only `30.2–34.9 msgs/ep` (vs. `1,440.0` for `Dense MAPPO` and `317.5–390.8` for `MA-DyRoLT-Style`). Consequently, under `256 B/step` finite bandwidth and `200 ms` delay, `R2C-MAPPO` maintains **`PDR = 1.000`** while `Dense MAPPO` collapses to `0.250` and `0.519`.
2. **Paired Return Comparisons:** Under `delay_100ms`, `R2C-MAPPO` outperforms `Dense MAPPO` by `+6.00` return (`t = 4.37, p = 0.049, d = 2.52`). Across `ideal`, `loss_20pct`, `burst_ge`, and `combined_stress`, `R2C-MAPPO` beats `Dense MAPPO` by `+4.43` to `+5.44` return (`p = 0.079–0.180`).
3. **Honest Early-Budget Comparison:** At `8,192` steps, `MAPPO (No Comm)` (`-7.32`) and `TarMAC-Style` (`-7.23 to -8.51`) achieve higher returns than `R2C-MAPPO` (`-10.36 to -11.36`) because fewer policy heads converge faster under short CPU budgets.

---

## 3. Component Ablation Results (2 Seeds, Gilbert-Elliott + Delay)

| Variant | Return (Mean ± Std) | Orders | Collisions | Attempted Msgs | PDR | Mean AoI (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_mappo_no_comm` | `-7.84 ± 2.49` | `0.00` | `130.25` | `0.0` | `1.000` | `0.0` |
| `A1_dense_mappo` | `-17.14 ± 1.12` | `0.00` | `164.88` | `1440.0` | `0.878` | `81.5` |
| `A2_event_trigger` | `-9.30 ± 2.72` | `0.00` | `124.38` | `391.5` | `0.880` | `89.0` |
| `A4_plus_adaptive_topk` | `-8.02 ± 2.11` | `0.00` | `157.13` | `1.8` | `0.969` | `27.1` |
| **`A5_plus_cache_only`** | **`-4.43 ± 2.88`** | **`0.25`** | **`118.25`** | `27.6` | **`0.976`** | `107.0` |
| `A6_full_r2c_mappo` | `-12.71 ± 1.51` | `0.00` | `157.25` | `0.5` | `0.969` | `36.2` |
| `R1_no_risk` | `-12.69 ± 0.38` | `0.00` | `226.88` | `0.0` | `1.000` | `0.0` |
| `R2_fixed_top1` | `-8.61 ± 3.24` | `0.25` | `166.88` | `153.5` | `0.934` | `80.2` |
| `R4_no_aoi_pred` | **`-4.43 ± 2.88`** | **`0.25`** | **`118.25`** | `27.6` | **`0.976`** | `107.0` |

**Ablation Findings:**
- **Risk Estimation Matters for Safety:** Disabling the interaction-risk estimator (`R1_no_risk`) increased collisions from `157.25` to **`226.88`** (+44.3%).
- **Adaptive Top-K vs Fixed Top-1:** Forcing fixed Top-1 (`R2_fixed_top1`) increased traffic to `153.5 msgs/ep` and lowered PDR to `0.934`.
- **Cache Reuse vs. AoI Weighting (Honest Negative/Inconclusive Result at 6k Steps):** `A5_plus_cache_only` / `R4_no_aoi_pred` (`-4.43` return, `0.25` orders, `27.6` msgs) outperformed `A6_full_r2c_mappo` (`-12.71` return, `0.5` msgs) at `6,144` steps. This aligns with TGN-APC [R13]: cache reuse yields clear benefits under bursty loss, whereas explicit AoI/uncertainty weighting can cause an under-trained trigger to suppress transmissions prematurely (`0.5` msgs/ep) before the actor learns to utilize predicted states.

---

## 4. Limitations

1. **Synthetic Channel Abstraction:** `StochasticChannelSimulator` models Bernoulli drops, Gilbert-Elliott bursts, queues, and delays abstractly and is not a physical IEEE 802.11 / 5G RF model.
2. **Simulation-Only Study:** Evaluated exclusively in continuous 2D simulation without physical AMR hardware validation.
3. **Pilot Training Budget:** Due to CPU compute constraints, multi-seed runs used `6,144–8,192` environment steps/seed (`3` seeds for benchmark, `2` seeds for ablations). Full task convergence requires scaling to `100,000+` steps across `5–10` seeds.
4. **Adapted Baselines:** `IC3Net-Style`, `TarMAC-Style`, `TGN-APC-Style`, and `MA-DyRoLT-Style` are adaptations to our continuous-control warehouse CTDE interface rather than literal reproductions of their original discrete/SMAC or VMAS codebases.
