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

## 2. Final Verification Completed
- Added `"r2c_mappo_v3"` preset (`E7b_gru_stability`) in `backend/app/rl/r2c/r2c_mappo.py`, preserving `"r2c_mappo"` (`v2`) bit-for-bit untouched.
- Held-out stress (`default_ge`, `ideal`, `bw_limited_256B`, `combined_stress`) & 16-cell generalization (`stage1_stress_comparison.csv`, `stage1_generalization_16cell.csv`, `stage1_stats.json`) completed: `v3` beat `v2` on 16/16 cells in both `DET` (`p<1e-6, d=2.26`) and `STO` (`p=1e-6, d=2.04`).
- Full backend test suite: `78 passed, 0 failed` (`pytest -q`).
- Live Digital Twin (`SimulationManager`) verified loading both `v2` (`r2c_mappo_v2`) and `E7b v3` (`r2c_mappo_v3`) with `checkpoint_status="loaded"`, `action_source="neural_actor"`, `fallback_active=False`.
- Final report written to `artifacts/research_suite/reports/r2c_mappo_full_architecture_audit_and_improvement.md`.
- **Stage 1 Gate:** Stopped before launching any 500K or 1M+ campaign; awaiting explicit user approval.
