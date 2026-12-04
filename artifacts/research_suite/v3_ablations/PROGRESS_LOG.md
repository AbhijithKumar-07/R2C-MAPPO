# Stage 1 R2C-MAPPO v3 Ablation & Audit Progress Log

**Branch:** `feat/r2c-v3-ablation-improvements` (branched from `main` @ `9175755`)  
**Paused 500K Queues:** Untouched (`ippo` s42/s101 complete @ 500k; `r2c_mappo` s42 paused @ 319,488; all `runs/` 100k, `runs_250k/` 250k, and `evaluation_250k/` archives untouched).

## 1. Completed Controlled Ablations (`50,688` steps, Seeds `[42, 101, 202]`, `12` Envs)

| Variant | Val Best (3s) | `DET` Ret (best / final) | `DET` Ord (`final`) | `DET` Coll (`final`) | `STO` Ret (best / final) | `STO` Coll (`final`) | Msgs (`DET` / `STO`) | AoI (`DET` / `STO`) | EV | FPS | Source CSV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E0_orig_r2c_v2` | 6.29 | 2.47±2.03 / 2.45±2.07 | 0.21 | 94.1 | 7.72±1.24 / 7.32±1.41 | 64.9 | 0.0 / 112.2 | 0.0 / 257.4 | 0.108 | 173.0 | `phase1a_w1.csv` |
| `E1_no_cache` | 14.74 | 15.57±2.41 / 15.57±2.41 | 1.54 | 85.6 | 13.20±2.52 / 13.64±2.10 | 63.0 | 9.0 / 120.7 | 31.8 / 75.3 | 0.190 | 185.2 | `phase1a_w1.csv` |
| `E2_kinematic_decay_cache` | 12.07 | 15.30±6.19 / 14.65±6.12 | 1.54 | 77.0 | 14.52±5.56 / 16.12±5.67 | 50.9 | 7.1 / 133.2 | 66.1 / 152.2 | 0.139 | 168.4 | `phase1a_w1.csv` |
| `E3_raw_reencode_cache` | 13.13 | 13.76±5.43 / 13.36±4.77 | 1.33 | **66.1** | 13.15±4.36 / 15.48±5.66 | **45.9** | 25.4 / 142.6 | 81.6 / 151.5 | 0.141 | 166.9 | `phase1a_w2.csv` |
| `E4_ema_target_cache` | 14.31 | 15.08±9.77 / 16.89±7.27 | 1.88 | 79.4 | 16.31±6.16 / 15.87±3.57 | 63.8 | 4.8 / 116.0 | 49.1 / 153.7 | 0.151 | 177.8 | `phase1a_w2.csv` |
| `E5_routing_min_k1` | 16.64 | **18.35±7.78** / 18.47±8.02 | 2.08 | 89.8 | 16.82±2.48 / 16.62±2.47 | 60.8 | 50.1 / 235.5 | 93.5 / 145.8 | **0.194** | 140.2 | `phase1b_w2.csv` |
| `E6_risk_trigger_and_actor` | 16.07 | 15.96±2.70 / 15.96±2.70 | 1.83 | 90.8 | 16.27±1.87 / 14.67±3.04 | 63.3 | 193.1 / 434.1 | 122.5 / 133.0 | 0.149 | 162.1 | `phase1b_w2.csv` |
| `E6b_risk_trigger_no_prior` | 7.56 | 10.09±7.29 / 11.35±4.83 | 1.17 | 86.0 | 13.14±5.83 / 13.23±3.83 | 63.8 | 81.3 / 285.4 | 120.9 / 141.6 | 0.137 | 171.5 | `phase1b_w2.csv` |
| `E7a_res_mlp_stability` | 19.46 | 17.31±9.01 / 17.31±9.01 | **2.83** | 172.5 | 16.52±6.50 / 14.57±5.84 | 122.8 | 0.8 / 169.6 | 47.8 / 151.1 | 0.028 | 148.2 | `phase1c_w1.csv` |
| **`E7b_gru_stability` (`v3` Winner)** | **21.60** | 17.64±3.31 / **18.85±1.43** | **2.67** | 132.3 | **18.79±2.22** / **18.10±2.97** | 91.2 | 9.3 / 129.9 | 46.7 / 152.7 | 0.016 | 170.4 | `phase1c_w1.csv` |
| `E7c_res_mlp_cosine_novclip` | 6.34 | 6.82±12.12 / 13.61±8.17 | 2.25 | 175.0 | 9.23±6.91 / 9.91±5.80 | 121.8 | 0.2 / 184.5 | 12.5 / 149.8 | 0.152 | 131.1 | `phase1c_w2_novclip.csv` |
| `E7d_gru_cosine_novclip` | 10.67 | 16.57±3.27 / 17.28±4.21 | 2.33 | 129.2 | 16.13±2.48 / 17.27±1.97 | 85.1 | 0.0 / 131.0 | 0.0 / 153.3 | 0.142 | 97.5 | `phase1c_w2_novclip.csv` |
| `E8_combined_v3` | 14.94 | 13.58±3.69 / 14.24±4.70 | 2.25 | 142.8 | 16.73±2.69 / 16.48±2.95 | 87.7 | 397.0 / 591.8 | 128.7 / 123.0 | 0.084 | 124.7 | `phase2_e8_candidates.csv` |
| `E8b_resmlp_combined_v3` | 5.69 | 7.07±2.92 / 7.65±3.20 | 1.50 | 154.2 | 6.62±4.10 / 8.91±3.54 | 102.8 | 463.2 / 680.7 | 113.2 / 118.4 | 0.119 | 90.1 | `phase2_e8_candidates.csv` |
| `E8c_v3_gru_mink_fixedclip` | 5.51 | 12.78±10.31 / 12.04±10.26 | 1.71 | 155.3 | 13.98±6.72 / 14.79±4.80 | 95.5 | 0.0 / 172.9 | 0.0 / 151.1 | 0.026 | 97.4 | `phase2_e8c.csv` |
| `E8d_v3_gru_risktrig_cal` | 11.36 | 15.71±10.46 / 13.72±9.34 | 2.00 | 137.4 | 16.83±6.46 / 19.21±7.59 | 91.9 | 53.8 / 269.7 | 92.5 / 144.2 | 0.021 | 95.8 | `phase2_e8d.csv` |
| `E8e_v3_proven_core` | 13.54 | 14.10±5.45 / 15.24±3.46 | 2.29 | 130.1 | 17.68±1.74 / 17.63±1.14 | 75.5 | 0.0 / 158.8 | 0.0 / 152.5 | 0.022 | 40.8 | `phase2_e8e.csv` |
| `E8f_v3_proven_cal_risk` | 14.59 | 12.62±9.04 / 15.17±4.04 | 1.88 | 108.1 | 14.79±4.20 / 14.32±2.93 | 82.0 | 89.3 / 266.9 | 74.8 / 144.8 | 0.030 | 40.4 | `phase2_e8f.csv` |
| `E9a_v3_agent_state_critic` | 15.38 | 18.51±7.35 / 18.05±9.64 | 2.33 | 117.2 | 16.09±5.14 / 16.88±6.35 | 75.3 | 17.8 / 157.0 | 27.5 / 151.7 | 0.255 | 156.2 | `phase3_w1.csv` |
| `E9b_v3_agent_state_risktrig` | 12.94 | 15.26±11.52 / 17.60±10.38 | 2.17 | 97.1 | 16.04±6.67 / 16.82±5.28 | 69.0 | 41.5 / 195.0 | 125.2 / 149.2 | 0.252 | 155.6 | `phase3_w2.csv` |
| `E9c_v3_agent_state_novclip` | 12.81 | 15.60±7.95 / 16.96±8.67 | 2.12 | 97.1 | 14.26±5.11 / 14.40±2.85 | 82.4 | 25.0 / 189.8 | 44.2 / 150.0 | **0.554** | 152.9 | `phase3_w1.csv` |
| `E9d_v3_agent_state_risktrig_ethresh` | 6.29 | 12.67±1.88 / 14.33±3.70 | 1.50 | 94.8 | 13.47±3.74 / 14.91±2.75 | 66.2 | 4.2 / 164.5 | 72.5 / 151.6 | 0.242 | 152.7 | `phase3_w2.csv` |
| `E10a_v3_gru_risktrig_global` | 10.07 | 16.38±7.60 / 16.45±7.48 | 2.33 | 133.2 | 15.18±6.71 / 14.86±4.52 | 90.4 | 4.3 / 148.4 | 58.3 / 150.6 | 0.015 | 143.1 | `phase4_e10a.csv` |
| `E10b_v3_decent_critic_risktrig` | 16.62 | 18.35±5.23 / 19.02±3.97 | 2.38 | 102.1 | 19.56±3.77 / 17.52±2.06 | 76.8 | 39.5 / 189.3 | 91.5 / 149.6 | 0.334 | 142.7 | `phase4_e10b.csv` |
| `E10c_v3_decent_critic_clean` | 19.89 | 19.31±11.65 / 19.31±11.65 | 2.54 | 113.1 | 18.96±4.61 / **20.73±10.30** | **64.2** | 0.0 / 117.4 | 0.0 / 154.6 | 0.330 | 127.5 | `phase4_e10c.csv` |
| `E10d_v3_decent_critic_mild_risktrig` | 15.02 | 16.91±3.04 / 18.66±0.94 | 2.42 | 119.4 | 19.88±2.71 / 18.29±1.83 | 75.4 | 0.4 / 156.4 | 20.9 / 152.0 | 0.332 | 126.5 | `phase4_e10d.csv` |
| `E10e_v3_decent_novclip` | 14.66 | 18.81±3.63 / 17.70±1.90 | 2.25 | 105.6 | 15.71±4.47 / 14.93±3.22 | 70.5 | 79.6 / 141.8 | 104.1 / 152.7 | 0.527 | 161.8 | `phase4_e10e.csv` |
| `E10f_v3_ctde_stdclip_t030` | 14.37 | **20.33±5.55** / **19.50±5.50** | **2.62** | 113.5 | **20.19±5.91** / **20.55±4.32** | 74.8 | 6.6 / 88.5 | 36.7 / 156.2 | 0.051 | 161.6 | `phase4_e10f.csv` |

## 1B. `100K` Step Parity Benchmark (`101,376` steps, Seeds `[42, 101, 202]`, Held-Out vs `comparisons.csv`)

| Variant (`100K`) | `Val Best` | `default_ge` `DET` (`best` / `final`) | `ideal` (`DET` `t=0.24`) | `bw_limited_256B` (`DET`) | `combined_stress` (`DET`) | `bottleneck_N8` (`DET`) | Critic EV | Source CSV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E7b_gru_stability` (`v3` `t=0.24`)** | 33.20 | 37.76±5.69 / **40.36±7.79** | **41.24** (`4.92` ord, **`79.2`** coll, `38.7` msgs) | **41.39** (`4.96` ord, `82.9` coll, `40.0` msgs) | **42.72** (**`5.21`** ord, **`74.1`** coll, `34.9` msgs) | **24.28** (**`7.61`** ord, `329.3` coll) | 0.085 | `e7b_100k.csv` |
| **`E10f_v31_t024` (`v3.1` `t=0.24`)** | **34.16** | **39.19±5.84** / 38.07±4.49 | 37.68 (`4.67` ord, `86.6` coll, `42.5` msgs) | 38.05 (`4.62` ord, `83.8` coll, `45.4` msgs) | 41.43 (`4.96` ord, `78.8` coll, `45.6` msgs) | 22.32 (`6.78` ord, **`310.1`** coll) | **0.363** | `e10f_100k.csv` |
| `R2C-MAPPO v2` (`comparisons.csv`) | — | — | 29.34 (`3.33` ord, `73.5` coll, `17.2` msgs) | 29.26 (`3.29` ord, `74.7` coll, `17.7` msgs) | 29.99 (`3.38` ord, `74.1` coll, `14.2` msgs) | *(250k: 17.03, 5.39 ord)* | — | `comparisons.csv` |

## 1C. `250K` & `500K` Multi-Seed Progression (`E7b`, `E10f`, `E10g_v32_sparse`, Seeds `[42, 101, 202]`)

| Variant & Budget | `Val Best` | `DET best_val` (`default_ge`) | `DET final` (`default_ge`) | `STO final` (`default_ge`) | `DET` Msgs (`final`) | `STO` Msgs (`final`) | Critic EV | Source CSV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E7b_v3_t024` (`250K`) | 36.89 | 38.66±8.38 | 37.82±7.83 | 34.64±8.13 | 115.2 | 131.3 | 0.480 | `e7b_250k.csv` |
| `E10f_v31_t024` (`250K`) | 45.19 | 44.87±1.39 | **50.06±2.07** | 40.95±3.12 | 81.5 | 158.7 | 0.651 | `e10f_250k.csv` |
| `E10g_v32_sparse` (`250K`, `t=0.50`) | **46.14** | **47.02±4.63** | 48.78±2.76 | **42.35±2.93** | **14.0** *(9.4 best)* | **75.8 (-52%)** | 0.623 | `e10g_250k.csv` |
| `E10f_v31_t024` (`500K`, `t=0.24`) | 47.97 | 49.06±3.62 | 53.48±2.96 | **48.24±3.92** | 154.5 | 170.2 | 0.695 | `e10f_500k.csv` |
| **`E10f_v31` (`500K`, `t=0.65`)** | 47.97 | 49.13±4.34 | **53.94±0.60** | — | **11.4 (-93%)** | — | 0.695 | `comparisons_500k_final.csv` |
| `E10g_v32_sparse` (`500K`, `t=0.50` / `0.60`) | **48.70** | 47.01±4.42 | 53.10±5.60 / 53.73±4.98 | 47.63±1.91 | 57.2 / 47.3 | **91.7 (-46%)** | **0.699** | `e10g_500k.csv` / `500k_final` |

## 1D. Complete `500K` Multi-Algorithm Benchmark (`evaluation_500k_v3/`, `final.pt`, 3 Seeds)

All `7` baselines (`runs_500k/`) plus `E10f` (`v3.1`, `th=0.65`) and `E10g` (`v3.2`, `th=0.60`) completed `500,736` steps/seed:
- **12-Scenario Overall Mean (`comparisons_500k_final.csv`):** **`R2C-MAPPO v3.1` ranked #1** (`53.51` return, `6.37` orders, `54.7` collisions, **`10.7` msgs/ep**, `82.8 ms` AoI, **`0.932` PDR**), ahead of `IPPO` (`52.53`, `0` msgs), `R2C-MAPPO v3.2 Sparse` (`51.97`, **`6.41`** ord, `44.0` msgs), `TarMAC` (`49.10`, `478.7` msgs), `MAPPO` (`48.92`), `Dense` (`44.49`, `1440.0` msgs), `Heuristic-A*` (`43.68`), `IC3Net` (`39.46`), `MA-DyRoLT` (`37.40`), and `TGN-APC` (`26.54`).
- **16-Cell Generalization (`generalization_500k_final.csv`):** **`R2C-MAPPO v3.1` ranked #1** (`48.50` return, `7.03` orders, `99.8` collisions, **`9.0` msgs/ep**), dominating `bottleneck_N8` (`40.05` ret, `10.50` orders, `222.6` collisions, `25.6` msgs/ep vs. `IPPO` `34.27` / `257.8`, `MAPPO` `29.81` / `357.6`, `TarMAC` `29.42` / `316.7`).

## 1E. Bottleneck `N=6` `500K` Diagnostic & Experimental `R2C-MAPPO v4` (`50K` `E11a–E11f`)

- **Bottleneck `N=6` Stress Proof (`evaluation_500k_bottleneck/bottleneck_stress_final.csv`):** `R2C-MAPPO v3.1 (th=0.65)` ranked **#1 across all `7` `bottleneck N=6` regimes** (`42.58–49.89` ret, `5.0–15.1` msgs/ep), beating `IPPO` (`+4.17` on `ideal`, `-21.6` coll; `+4.08` on `bw_256B` at `1.000` PDR) and `Dense` (`+24.51`, `p=0.0077`, `holm=0.0463`, `d=6.54`).
- **Experimental `v4` (`E11a–E11f`, `50K` 3-seed):** Enabled `use_e2e_raw_comm_grad`, `use_intent_kinematics`, `use_sender_need_trigger`, and hinged `use_lagrangian_rate_constraint` (`schema_version=r2c_mappo_v4`). Confirmed `-28.8%` to `-39.1%` collision reductions from `3.9–89.2` `STO` msgs vs `0`-msg `DET` runs, and `E11e` (`+E2E intent`) over `E11d` (`+3.29 DET` / `+3.13 STO`), while showing `E10f (v3.1)` remains superior at `50K` (`19.50 DET`, `20.55 STO`). See [r2c_mappo_v4_design_and_ablation.md](../reports/r2c_mappo_v4_design_and_ablation.md).

## 2. Final Verification Completed
- Registered `"r2c_mappo_v3"`, `"r2c_mappo_v3_1"` (`trigger_eval_threshold=0.65`), `"r2c_mappo_v3_2"`, and experimental `"r2c_mappo_v4"` in `backend/app/rl/r2c/r2c_mappo.py`, preserving `"r2c_mappo"` (`v2`) untouched.
- Full backend test suite: `.\.venv\Scripts\python.exe -m pytest -q` -> **`80 passed, 1 warning`** (after final `v4` & `SimulationManager` parity tests).
- Live Digital Twin (`SimulationManager`) verified loading `v2`, `E7b v3`, `500K E10f v3.1`, and `500K E10g v3.2` with `checkpoint_status="loaded"`, `action_source="neural_actor"`, and `fallback_active=False`.
- Consolidated into single branch `main` (fast-forward merge of `feat/r2c-v3-ablation-improvements`, local & remote feature branch removed per user approval).
