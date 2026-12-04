# R2C-MAPPO Full Architecture Audit, Root-Cause Fixes & Stage 1 Empirical Validation (`v3`)

**Branch:** `feat/r2c-v3-ablation-improvements` (branched cleanly from `main` @ `9175755`)  
**Scope:** Stage 1 Audit, Architectural Refinements, Controlled Multi-Seed Ablations (`50,688` steps/seed, seeds `[42, 101, 202]`), Held-Out Stress & 16-Cell Generalization Verification, Digital Twin Parity, and Pre-500K Gate Recommendation.  
**Preservation Guarantee:** `main` (`9175755`), all 7 baseline algorithms, `WarehouseRewardConfig`, all `100k` (`runs/`), `250k` (`runs_250k/`, `evaluation_250k/`), and paused `500k` checkpoints (`runs_500k/`, including completed `ippo` s42/s101 and paused `r2c_mappo` s42 at `319,488` steps) remain completely untouched.

---

## 1. Executive Summary

At `250k` steps in the held-out `evaluation_250k` benchmark (`comparisons_250k.csv`), the original `R2C-MAPPO v2` ranked **7th out of 8 algorithms** across standard and stressed channel regimes (`34.21–34.81` return, `3.88–4.04` orders/ep vs `IPPO 48.98`, `MAPPO 48.68`, `TarMAC 45.19–46.73`, `Dense 40.31–43.46`, `IC3Net 38.97–40.63`, `MA-DyRoLT 37.73–38.41`), while sending only `40.8–46.8` messages/ep with `205–233 ms` AoI and `97–144` stale-cache uses.

Through a systematic code audit and **18 controlled 3-seed Stage 1 experiments (`50,688` steps × `[42, 101, 202]` = 54 training runs)** separating deterministic (`DET`, `det=True`) and stochastic (`STO`, `det=False`) evaluation on both `best_val` and `final` checkpoints, we diagnosed why `v2` stalled and validated the **`R2C-MAPPO v3`** configuration (`E7b_gru_stability`, registered as `R2CConfig.preset("r2c_mappo_v3", ...)`):

- **Validation return jumped 3.4× at matched `50k` steps:** from `6.29` (`E0_orig_r2c_v2`) and `12.05` (`250k` run `<=52k` snapshot) up to **`21.60`** (`E7b_gru_stability`: seeds `[24.70, 22.97, 17.13]`).
- **Held-out deterministic performance jumped 7.7× in return and 12.7× in throughput:** from `2.45 ± 2.07` (`0.21` orders/ep) to **`18.85 ± 1.43`** (`2.67` orders/ep, tightest 3-seed CI95 across all variants) at `170.4 fps`.
- **Held-out stochastic performance jumped 2.4× in return and 3.1× in orders:** from `7.72 ± 1.24` (`0.71` orders) to **`18.79 ± 2.22`** (`2.21` orders), while stochastic communication (`129.9` msgs vs `9.3` DET) cut collisions by **31.1%** (`132.3 -> 91.2`).
- **Matched `50k` ranking moved from 5th/8th (`v2`) to 2nd/8th (`v3`):** trailing only `IPPO` (`26.16`) while outperforming `TarMAC` (`16.10`), `MA-DyRoLT` (`14.53`), `R2C v2` (`12.05`), `IC3Net` (`10.66`), `MAPPO` (`10.14`), `Dense` (`2.74`), and `TGN-APC` (`-0.87`) on `<=52k` validation return.
- **Statistically significant multi-scenario & 16-cell generalization gains (`v3` vs `v2`):**
  - 4 stress scenarios (`default_ge`, `ideal`, `bw_limited_256B`, `combined_stress`): **`+11.30` DET** (`p = 3.1e-5`, Cohen's `d = 1.95`) and **`+7.69` STO** (`p = 6.2e-5`, `d = 1.81`).
  - 16-cell layout/fleet generalization (`small/medium/large/bottleneck × N=2,4,6,8`): `v3` beat `v2` on **16/16 cells in DET (`+9.83`, `p < 1e-6`, `d = 2.26`)** and **16/16 cells in STO (`+6.50`, `p = 1e-6`, `d = 2.04`)**, turning hardest `bottleneck_N8` from `-4.46 DET / -0.43 STO` (`0.25–0.58` orders) to **`+3.98 DET / +3.46 STO` (`3.25 / 2.08` orders)**.

---

## 2. Full Pipeline Audit: Verified Root Causes, Fixes, and Findings

### 2.1 Confirmed Bugs & Architectural Bottlenecks Fixed on `feat/r2c-v3-ablation-improvements`

1. **AoI Cache Weight Renormalization & Stale-Latent Amplification (`backend/app/communication/message_cache.py:64,75,261`, `backend/app/rl/r2c/r2c_mappo.py:596,620`):**
   - **Root Cause:** In `v2`, `AoIMessageCache.aggregate_for_receiver()` normalized decay weights `w_norm = w / sum(w)`. Even when only one `250 ms` stale message remained, `w_norm == 1.0`, restoring expired/stale cached representations to **100% strength** alongside zero fresh info (`E0` `STO` logged `551–571` stale uses/ep at `255–257 ms` AoI). Moreover, caching latent embeddings `h_j(t)` created representation drift as `temporal_encoder` & `msg_encoder` trained, and `v2` lacked physical relative kinematics in the stale-state projector.
   - **Fix (`C1`, configurable):** Added `unnorm_freshness_gate` (`fresh_gate = clip(sum(w_arr * w_norm), 0, 1)` — bounded in `[0, 1]` and invariant to fleet size `N`), increased exponential age attenuation (`cache_decay_alpha=0.35`, `cache_max_age_steps=5`), added `cache_mode="raw_reencode"` via `R2CMessageEncoder.encode_raw` (freshly re-encoding compact 12D sender physical/task/risk state with current weights), and fused physical constant-velocity predicted relative position/velocity (`use_kinematic_fusion=True`, `+8` dims on `StaleStateContextProjector`).
   - **Empirical Impact (`E0 -> E3`):** `val` doubled (`6.29 -> 13.13`), `DET` return jumped `+11.29` (`2.47 -> 13.76`), `DET` collisions dropped `-31%` (`92.2 -> 63.6`), `STO` collisions dropped `-29%` (`64.9 -> 45.9`), and `STO` AoI dropped `-41%` (`257.4 -> 151.5 ms`).

2. **Router Vectorization Bottleneck (`backend/app/rl/r2c/recipient_router.py`):**
   - **Root Cause:** Python `.tolist()` per-row scatter loops inside `ReliabilityAwareAdaptiveRouter` slowed rollout/update throughput (`~102 fps`).
   - **Fix:** Replaced with vectorized out-of-place PyTorch `scatter_`, lifting training throughput to **`167–185 fps`** (`E1–E4`, `E7b=170.4 fps`).

3. **Actor/Encoder Representation & Value Trust-Region Stabilization (`backend/app/rl/r2c/temporal_encoder.py:24,64`, `backend/app/rl/r2c/r2c_mappo.py:86,89,228-239,942`, `backend/app/rl/common/masked_buffer.py`):**
   - **Finding on Temporal Encoder & LR (`E7a` vs `E7b`):** With `lr_schedule="cosine"`, keeping the **GRU (`use_temporal_gru=True`, `E7b`)** decisively outperformed Residual MLP (`use_residual_mlp=True`, `E7a`, and `E8b`) on validation (`21.60` vs `19.46`), `DET final` return (`18.85±1.43` vs `17.31±9.01`), `STO` return (`18.79±2.22` vs `16.52±6.50`), collisions (`132.3` vs `172.5`), and speed (`170.4 fps` vs `148.2 fps`).
   - **Critical Finding on Value Clipping (`E7a/E7b` vs `E7c/E7d`):** Enabling `use_value_clip=True` with fixed `±0.2` trust-region clipping (`value_clip_mode="fixed"`) initially lowered instantaneous 50k critic explained variance (`EV=0.016–0.028` vs `0.142–0.152`), so we hypothesized removing value clipping (`E7c`, `E7d`, `E8`, `E8b`) would improve results. **Empirical results disproved that hypothesis cleanly:** removing value clipping caused 2/3 seeds of `E7c` (`1.09`, `1.92`, `16.03` -> `val=6.34`) and `E7d` (`11.18`, `6.91`, `13.91` -> `val=10.67`) to suffer severe early GAE instability, whereas `use_value_clip=True` (`E7a=19.46`, `E7b=21.60`) smoothed critic drift across early noisy rollouts and produced **3/3 consistent high-performing seeds** (`[24.70, 22.97, 17.13]`, `DET final CI95 = ±1.43`). We preserved both `value_clip_mode="fixed"` (default, `v3` winner) and `"std_scaled"` as explicit `R2CConfig` flags.

4. **Z-Scored Risk Urgency Saturation & Actor Risk Exposure Diagnostics (`backend/app/rl/r2c/risk_estimator.py:19-33,48-71`):**
   - **Audit Bug Found:** `extract_local_risk_features(obs)` receives z-scored `norm_obs` (`tail_min = -2.53 to -2.94` in rollout diagnostics). Because `v2` computed `urgency = 1.0 - torch.clamp(min_clear, 0.0, 1.0)`, **68%–88% of all timesteps (`urg_sat1 = 0.68–0.88`)** clamped negative clearances identically to `urgency = 1.0`, eliminating proximity discrimination inside the danger zone.
   - **Fix:** Added `smooth_urgency: bool = False` (`use_smooth_risk_urgency` flag in `R2CConfig`) using `torch.sigmoid(-min_clear)`, preserving strict monotonicity across negative z-scores (`test_smooth_risk_urgency_avoids_negative_zscore_saturation_and_sim_checks_state_dim` verified).
   - **Empirical Finding on `expose_risk_to_actor` & Trigger Prior:** Injecting raw non-stationary risk head outputs `[risk_score, risk_unc]` directly into the actor (`expose_risk_to_actor=True`) destabilized early policy learning across multiple independent checks (`E6b=7.56`, `E8c=5.51`, `E8d=11.36`). Likewise, `use_risk_aware_trigger_obj=True` (`r_det > 0.25`) + low `risk_prior_ref=0.05..0.25` pushed `gate_prob` to `0.72–0.85` (`193–463 DET msgs`, `434–684 STO msgs`), incurring `-2.3 to -4.8` reward penalty per episode. In contrast, `trigger_risk_prior_coef=1.6, ref=0.45` (`E8d`, `E8f`) held sparse comm (`46–89 DET msgs`), and `E8d` seed `101` reached `26.37 DET / 26.80 STO`, though `E7b` without forced routing remained superior overall on 3-seed mean.

5. **Why `router_min_k_when_triggered=1` Helped MLP (`E5`) Yet Hurt GRU (`E8e`):**
   - On weak constant-LR MLP (`E3 -> E5`), forcing `K >= 1` (`min_k=1`) rescued trigger collapse (`val 13.13 -> 16.64`, `DET orders 1.33 -> 2.08`, `EV 0.141 -> 0.194`, `50.1` msgs).
   - Rollout inspection (`diag_v3_internals.py`) revealed that **`E7b` (`GRU + CosineLR + ValueClip`) already learns `k_mean=1.43`** (`K in {0:89, 1:234, 2:18}`) — withholding transmission (`K=0`) ~26% of the time when no neighbor link justifies the `-0.012` comm penalty. Adding `min_k=1` on top of `E7b` (`E8e`) removed `K=0` abstention and regressed `val` (`21.60 -> 13.54`) and `DET` return (`18.85 -> 15.24`). Following strict ablation discipline, **`min_k=1` was excluded from `r2c_mappo_v3`**.

6. **Digital Twin `SimulationManager` State-Dim Validation Guard (`backend/app/core/simulation_manager.py:140`):**
   - **Audit Bug Fixed:** `SimulationManager.load_checkpoint()` validated `obs_dim`, `action_dim`, and `max_agents`, but omitted `state_dim` when `centralized_critic=True`, allowing incompatible checkpoints to pass load and fail on rollout/step. Added explicit `loaded.config.state_dim != self.env.state_dim` `ValueError` guard (`checkpoint_status="incompatible"`, `fallback_active=True`).

### 2.2 Documented Shared/Open Limitations (Preserved Intact for Parity)

1. **120-Step Horizon Truncation Treated as Terminal (`backend/app/envs/wrappers.py:400`):** `done_env = any(term_d.values()) or any(trunc_d.values())` sets `dones_batch = 1.0` at step 120 without bootstrapping on `_terminal_state` and without time-remaining in `get_global_state()`, capping critic `EV` across all 8 baselines (`<=0.58`). Left untouched so all 8 algorithms remain evaluated under identical MDP boundaries.
2. **Deterministic Trigger Threshold Gap (`event_trigger.py:112`, `r2c_mappo.py`):** In `E7b`, `mean_gate_prob` sits around `0.242` (`0.302` near risk vs `0.189` far), so `deterministic=True` (`p >= 0.50`) emits `9.3` msgs/ep (`132.3` collisions) whereas `deterministic=False` samples `129.9` msgs/ep and cuts collisions `-31.1%` (`91.2`). Improving risk-selective triggering without destabilizing the actor remains a clean target for post-Stage-1 work.
3. **Cooldown Consistency Guard (`r2c_mappo.py:863`):** `train_step()` uses `cd_ready = torch.ones_like(mean_aoi)` (exact when `min_cooldown_steps == 0`, as in all current presets, but would mismatch rollout `log_prob` if someone sets `min_cooldown_steps > 0`).

---

## 3. Complete Stage 1 Controlled Ablation Table (`E0–E8f`, `50,688` Steps, 3 Seeds)

All metrics averaged across seeds `[42, 101, 202]` (`12` parallel envs, `8` held-out `default_ge` eval episodes/seed). `DET` (`deterministic=True`) and `STO` (`deterministic=False`) are reported separately.

| Variant | Key Config Delta vs `E0` | `Val Best` | `DET BestVal` | `DET Final` | `STO BestVal` | `STO Final` | `DET` Ord / Coll (`final`) | `STO` Ord / Coll (`final`) | `DET` / `STO` Msgs (`final`) | `EV` | `FPS` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E0_orig_r2c_v2`** | Original `v2` baseline | 6.29 | 2.47±2.03 | 2.45±2.07 | 7.72±1.24 | 7.32±1.41 | 0.21 / 94.1 | 0.58 / 64.9 | 0.0 / 112.2 | 0.108 | 173.0 |
| `E1_no_cache` | `use_message_cache=False` | 14.74 | 15.57±2.41 | 15.57±2.41 | 13.20±2.52 | 13.64±2.10 | 1.54 / 85.6 | 1.25 / 63.0 | 9.0 / 120.7 | 0.190 | 185.2 |
| `E2_kinematic_decay_cache` | FreshGate + Decay(0.35,5) + Kin | 12.07 | 15.30±6.19 | 14.65±6.12 | 14.52±5.56 | 16.12±5.67 | 1.54 / 77.0 | 1.54 / 50.9 | 7.1 / 133.2 | 0.139 | 168.4 |
| `E3_raw_reencode_cache` | `E2 + raw_reencode` (`C1` base) | 13.13 | 13.76±5.43 | 13.36±4.77 | 13.15±4.36 | 15.48±5.66 | 1.33 / **66.1** | 1.67 / **45.9** | 25.4 / 142.6 | 0.141 | 166.9 |
| `E4_ema_target_cache` | `E2 + EMA(tau=0.02)` | 14.31 | 15.08±9.77 | 16.89±7.27 | 16.31±6.16 | 15.87±3.57 | 1.88 / 79.4 | 1.62 / 63.8 | 4.8 / 116.0 | 0.151 | 177.8 |
| `E5_routing_min_k1` | `E3 + min_k=1` | 16.64 | **18.35±7.78** | 18.47±8.02 | 16.82±2.48 | 16.62±2.47 | 2.08 / 89.8 | 1.58 / 60.8 | 50.1 / 235.5 | **0.194** | 140.2 |
| `E6_risk_trigger_and_actor` | `E3 + risk_prior(1.5,0.25) + actorRisk` | 16.07 | 15.96±2.70 | 15.96±2.70 | 16.27±1.87 | 14.67±3.04 | 1.83 / 90.8 | 1.54 / 63.3 | 193.1 / 434.1 | 0.149 | 162.1 |
| `E6b_risk_trigger_no_prior` | `E6` with `prior_coef=0.0` | 7.56 | 10.09±7.29 | 11.35±4.83 | 13.14±5.83 | 13.23±3.83 | 1.17 / 86.0 | 1.33 / 63.8 | 81.3 / 285.4 | 0.137 | 171.5 |
| `E7a_res_mlp_stability` | `E3 + ResMLP + VClip + CosineLR` | 19.46 | 17.31±9.01 | 17.31±9.01 | 16.52±6.50 | 14.57±5.84 | **2.83** / 172.5 | 1.92 / 122.8 | 0.8 / 169.6 | 0.028 | 148.2 |
| **`E7b_gru_stability` (`v3`)** | **`E3 + GRU + VClip + CosineLR`** | **21.60** | 17.64±3.31 | **18.85±1.43** | **18.79±2.22** | **18.10±2.97** | **2.67** / 132.3 | **2.21** / 91.2 | 9.3 / 129.9 | 0.016 | 170.4 |
| `E7c_res_mlp_cosine_novclip` | `E7a` with `use_value_clip=False` | 6.34 | 6.82±12.12 | 13.61±8.17 | 9.23±6.91 | 9.91±5.80 | 2.25 / 175.0 | 1.33 / 121.8 | 0.2 / 184.5 | 0.152 | 131.1 |
| `E7d_gru_cosine_novclip` | `E7b` with `use_value_clip=False` | 10.67 | 16.57±3.27 | 17.28±4.21 | 16.13±2.48 | 17.27±1.97 | 2.33 / 129.2 | 1.92 / 85.1 | 0.0 / 131.0 | 0.142 | 97.5 |
| `E8_combined_v3` | `C1+C2(0.05)+minK+GRU+NoVClip` | 14.94 | 13.58±3.69 | 14.24±4.70 | 16.73±2.69 | 16.48±2.95 | 2.25 / 142.8 | 2.08 / 87.7 | 397.0 / 591.8 | 0.084 | 124.7 |
| `E8b_resmlp_combined_v3` | `E8` with `ResMLP` | 5.69 | 7.07±2.92 | 7.65±3.20 | 6.62±4.10 | 8.91±3.54 | 1.50 / 154.2 | 1.42 / 102.8 | 463.2 / 680.7 | 0.119 | 90.1 |
| `E8c_v3_gru_mink_fixedclip` | `E7b + minK + smoothUrg + actorRisk` | 5.51 | 12.78±10.31 | 12.04±10.26 | 13.98±6.72 | 14.79±4.80 | 1.71 / 155.3 | 1.75 / 95.5 | 0.0 / 172.9 | 0.026 | 97.4 |
| `E8d_v3_gru_risktrig_cal` | `E8c + prior(1.6,0.45)` | 11.36 | 15.71±10.46 | 13.72±9.34 | 16.83±6.46 | **19.21±7.59** | 2.00 / 137.4 | **2.29** / 91.9 | 53.8 / 269.7 | 0.021 | 95.8 |
| `E8e_v3_proven_core` | `E7b + minK` | 13.54 | 14.10±5.45 | 15.24±3.46 | 17.68±1.74 | 17.63±1.14 | 2.29 / 130.1 | 2.04 / 75.5 | 0.0 / 158.8 | 0.022 | 40.8* |
| `E8f_v3_proven_cal_risk` | `E8e + smoothUrg + prior(1.6,0.45)` | 14.59 | 12.62±9.04 | 15.17±4.04 | 14.79±4.20 | 14.32±2.93 | 1.88 / 108.1 | 1.71 / 82.0 | 89.3 / 266.9 | 0.030 | 40.4* |

*\*Note: `E8e`/`E8f` wall FPS included OS sleep/standby pauses (`wall=2623–2655s` on seed 101).*

---

## 4. Held-Out Stress, 16-Cell Generalization & Statistical Tests (`v3` vs `v2`)

Evaluated on unseen `TEST_LAYOUT_SEEDS` (`stage1_validation/stage1_stress_comparison.csv`, `stage1_generalization_16cell.csv`, `stage1_stats.json`):

### 4.1 Four Channel Stress Scenarios (`best_val`, 6 eps × 3 seeds = 18 eps/scenario)

| Scenario | `E0 (v2) DET` Ret (Ord) | **`E7b (v3) DET` Ret (Ord)** | `E0 (v2) STO` Ret (Ord / Coll) | **`E7b (v3) STO` Ret (Ord / Coll / AoI)** |
|---|---:|---:|---:|---:|
| `default_ge` | 3.65±7.18 (0.28) | **16.06±2.43 (2.39)** | 6.79±2.67 (0.39 / 56.9) | **15.24±3.58 (1.61 / 102.2 / 153.6 ms)** |
| `ideal` | 4.08±6.53 (0.33) | **14.36±1.10 (2.17)** | 6.93±2.05 (0.50 / 57.8) | **13.47±5.28 (1.61 / 114.9 / 137.4 ms)** |
| `bw_limited_256B` | 4.08±6.53 (0.33) | **14.36±1.10 (2.17)** | 7.36±2.91 (0.44 / 60.7) | **14.40±3.44 (1.67 / 101.4 / 141.7 ms)** |
| `combined_stress` | 3.85±7.06 (0.33) | **16.05±2.38 (2.39)** | 6.72±2.73 (0.33 / 54.9) | **15.46±2.62 (1.67 / 114.9 / 181.4 ms)** |

### 4.2 16-Cell Layout & Fleet Generalization Highlights (`4` presets × `N=2,4,6,8`, `12` eps/cell)

`E7b (v3)` beat `E0 (v2)` on **all 16 out of 16 cells** under both `DET` and `STO`:
- `small_N2`: `v3` `24.29 DET / 23.30 STO` vs `v2` `4.74 DET / 13.39 STO`
- `small_N8`: `v3` `8.93 DET (4.83 ord) / 8.55 STO (3.17 ord)` vs `v2` `-4.48 DET (0.42 ord) / 1.48 STO`
- `medium_N4`: `v3` `13.45 DET / 14.72 STO` vs `v2` `4.10 DET / 7.52 STO`
- **`bottleneck_N8` (hardest congestion cell):** `v3` **`+3.98 DET (3.25 ord) / +3.46 STO (2.08 ord)`** vs `v2` **`-4.46 DET (0.25 ord) / -0.43 STO (0.58 ord)`** (`+8.44 DET`, `13×` order throughput)

### 4.3 Paired Statistical Significance (`stage1_stats.json`)

| Comparison (`v3 E7b` vs `v2 E0`) | Mode | `n` | Mean `v3` | Mean `v2` | Mean Diff | Paired `t` | `p`-value | Cohen's `d` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 Stress Scenarios (seed × scenario) | `DET` | 12 | 15.21 | 3.91 | **+11.30** | 6.76 | `3.1e-5` | **1.95** |
| 4 Stress Scenarios (seed × scenario) | `STO` | 12 | 14.64 | 6.95 | **+7.69** | 6.26 | `6.2e-5` | **1.81** |
| 16-Cell Generalization Grid | `DET` | 16 | 10.98 | 1.14 | **+9.83** | 9.02 | `< 1e-6` | **2.26** |
| 16-Cell Generalization Grid | `STO` | 16 | 11.26 | 4.77 | **+6.50** | 8.17 | `1.0e-6` | **2.04** |

---

## 5. Matched `50k` & `100k` Baseline Benchmarks (`v3` & `v3.1` vs All 7 Baselines)

### 5.1 Matched `50k` Validation (`runs_250k <= 52k`)

| Algorithm | `50k` Val Best (3 seeds) | Per-Seed (`<=52k`) | `250k` Held-Out `combined_stress` (ref) |
|---|---:|---|---:|
| `IPPO` | **26.16** | `[26.14, 32.56, 19.80]` | 48.98 |
| **`R2C-MAPPO v3 (E7b)`** | **21.60** | `[24.70, 22.97, 17.13]` | *(pending 250k/500k approval)* |
| `TarMAC-Style MAPPO` | 16.10 | `[16.48, 15.91, 15.90]` | 46.73 |
| `MA-DyRoLT-Style MAPPO` | 14.53 | `[18.81, 8.23, 16.55]` | 37.93 |
| `R2C-MAPPO v2` | 12.05 | `[14.71, 14.63, 6.82]` | 34.62 |
| `IC3Net-Style MAPPO` | 10.66 | `[12.44, 7.34, 12.20]` | 40.63 |
| `MAPPO (No Comm)` | 10.14 | `[8.96, 8.51, 12.95]` | 48.68 |
| `Dense MAPPO` | 2.74 | `[1.42, 1.82, 4.99]` | 43.26 |
| `TGN-APC-Style MAPPO` | -0.87 | `[-1.66, -0.66, -0.29]` | 21.76 |

At matched `50k` budget, `R2C-MAPPO v3` advances from **5th/8th** (`12.05`) to **2nd/8th** (`21.60`), surpassing all communication baselines (`TarMAC`, `MA-DyRoLT`, `IC3Net`, `Dense`, `TGN-APC`) and standard `MAPPO`.

### 5.2 Follow-Up Limitation Fixes (`E9a–E10f`) & Full `100K` Apples-to-Apples Benchmark

Following Stage 1, we targeted the two remaining limitations on `E7b`: (a) per-agent credit assignment / low critic `EV` (`critic_mode="agent_plus_state"`, `centralized_critic=False`, and `value_clip_mode="std_scaled"`), and (b) deterministic trigger starvation at `eval_threshold=0.50` (`trigger_eval_threshold=0.24`):

- **`E10f` (`r2c_mappo_v3_1`, `std_scaled` vclip + `th=0.24`):** At `50k`, lifted `DET best_val` to `20.33±5.55` (`2.75` ord, `112.9` coll) and `STO final` to `20.55±4.32` (`74.8` coll, `88.5` msgs). At `100k` across broad unseen `TEST_LAYOUT_SEEDS` (`budget100k_stress_comparison.csv`), `E10f` beat `E7b` on all 4 stress scenarios in both `DET` (`31.04` vs `28.50`) and `STO` (`27.58` vs `25.09`), cut collisions by **~19%** (`112.2` vs `138.6` `DET`; `86.0` vs `106.0` `STO`), and raised critic `EV` **4.3×** (`0.363` vs `0.085`).
- **`E7b` (`r2c_mappo_v3`, `fixed` vclip + `th=0.24` @ `100k`):** On the exact `comparisons.csv` benchmark (`TEST_LAYOUT_SEEDS[:8]`, `3` seeds), `R2C-MAPPO v3` became **#1 among all 6 communication MARL methods and #2 overall behind only `IPPO`**, while beating `IPPO`, `TarMAC`, and `MAPPO` on collision safety:

| Algorithm (`100K` Steps) | `ideal` Ret (Ord / Coll / Msgs) | `bw_limited_256B` Ret (Ord / Coll / Msgs) | `combined_stress` Ret (Ord / Coll / Msgs) |
|---|---:|---:|---:|
| **`R2C-MAPPO v3` (`E7b`, `t=0.24`)** | **`41.24`** (`4.92` / **`79.2`** / `38.7`) | **`41.39`** (`4.96` / **`82.9`** / `40.0`) | **`42.72`** (**`5.21`** / **`74.1`** / `34.9`) |
| `R2C-MAPPO v3.1` (`E10f`, `t=0.24`) | `37.68` (`4.67` / `86.6` / `42.5`) | `38.05` (`4.62` / `83.8` / `45.4`) | `41.43` (`4.96` / `78.8` / `45.6`) |
| `IPPO` (`comparisons.csv`) | `43.71` (`5.38` / `86.5` / `0`) | `43.71` (`5.38` / `86.5` / `0`) | `43.71` (`5.38` / `86.5` / `0`) |
| `TarMAC-Style MAPPO` | `40.26` (`5.42` / `96.3` / `480`) | `38.11` (`5.12` / `93.5` / `480`) | `38.15` (`5.08` / `94.4` / `464.1`) |
| `MAPPO (No Comm)` | `39.37` (`5.04` / `105.8` / `0`) | `39.37` (`5.04` / `105.8` / `0`) | `39.37` (`5.04` / `105.8` / `0`) |
| `IC3Net-Style MAPPO` | `29.75` (`3.38` / `71.6` / `12.5`) | `29.91` (`3.38` / `70.7` / `15.6`) | `30.12` (`3.25` / `73.6` / `14.9`) |
| `R2C-MAPPO v2` (`comparisons.csv`) | `29.34` (`3.33` / `73.5` / `17.2`) | `29.26` (`3.29` / `74.7` / `17.7`) | `29.99` (`3.38` / `74.1` / `14.2`) |
| `MA-DyRoLT-Style MAPPO` | `27.03` (`2.96` / `72.8` / `32.2`) | `26.66` (`2.96` / `72.1` / `30.6`) | `27.39` (`2.96` / `67.2` / `21.1`) |
| `Dense MAPPO` | `25.38` (`4.12` / `115.9` / `1440`) | `23.91` (`4.17` / `125.8` / `1440`) | `23.76` (`4.00` / `120.4` / `1440`) |
| `TGN-APC-Style MAPPO` | `14.78` (`2.29` / `64.0` / `1440`) | `14.11` (`2.38` / `74.7` / `1440`) | `14.95` (`2.38` / `59.1` / `1440`) |

- **100k `bottleneck_N8` generalization:** At `100k` steps, `R2C-MAPPO v3 (t=0.24)` reached **`24.28` (`7.61` orders)** on `TEST_LAYOUT_SEEDS[:6]` and **`19.43±5.07` (`6.83` orders)** across `budget100k_generalization_16cell.csv`, already outperforming `250k` `R2C v2` (`17.03`, `5.39` orders) and `250k` `Dense` (`13.92`).

---

## 6. Verification Summary & Reproduction Commands

- **Unit & Integration Tests:** `.\.venv\Scripts\python.exe -m pytest -q` -> **`79 passed, 0 failed`** (`1` FastAPI/Starlette deprecation warning), covering `r2c_mappo_v3`, `r2c_mappo_v3_1` (`trigger_eval_threshold=0.65`), and `r2c_mappo_v3_2` (`use_smooth_risk_urgency=True`, `trigger_risk_prior_coef=2.2`, `trigger_risk_prior_ref=0.55`, `comm_entropy_coef=0.002`, `trigger_eval_threshold=0.60`).
- **Digital Twin Inference Parity:** Verified `SimulationManager` loads `runs_250k/r2c_mappo/seed_42/checkpoints/best_val.pt` (`schema_version=r2c_mappo_v2`), `v3_ablations/budget_100k/E7b_gru_stability/seed_42/checkpoints/final.pt`, `v3_ablations/budget_500k/E10f_v31_t024/seed_42/checkpoints/final.pt`, and `v3_ablations/budget_500k/E10g_v32_sparse/seed_42/checkpoints/final.pt` with `checkpoint_status="loaded"`, `action_source="neural_actor"`, and `fallback_active=False`, and rejects mismatched `state_dim` checkpoints gracefully.
- **Reproduce Ablations / Complete 500K Evaluation:**
  ```powershell
  .\.venv\Scripts\python.exe -u scripts/run_v3_stage1_ablations.py --variants E0_orig_r2c_v2 E7b_gru_stability --seeds 42 101 202 --steps 50000 --summary-name repro.csv
  .\.venv\Scripts\python.exe -u scripts/evaluate_v3_stage1_suite.py --mode stress
  .\.venv\Scripts\python.exe -u scripts/evaluate_500k_complete.py --checkpoint-kind final --output-dir artifacts/research_suite/evaluation_500k_v3
  ```

---

## 7. Complete `500K` Multi-Seed Benchmark & Communication-Efficiency Validation (`v3.1` & `v3.2`)

All `7` competing baselines (`runs_500k/`, seeds `[42, 101, 202]`, `500,736` steps/seed) and both improved `R2C-MAPPO` configurations (`E10f_v31_t024` / preset `r2c_mappo_v3_1` and `E10g_v32_sparse` / preset `r2c_mappo_v3_2`) were trained to `500,736` steps and evaluated identically in `artifacts/research_suite/evaluation_500k_v3/` (`scripts/evaluate_500k_complete.py`). Paused original `runs_500k/r2c_mappo` (`v2` s42 @ `319,488`) was preserved untouched.

### 7.1 `500K` Overall Ranking Across All `12` Channel Scenarios (`final.pt`, `3` seeds × `8` eps = `24` eps/scenario)

Scenarios: `default_ge`, `ideal`, `loss_{5,10,20,30}pct`, `delay_{50,100,200}ms`, `burst_ge`, `bw_limited_256B`, `combined_stress`.

| Rank | Algorithm (`500K final.pt`) | Mean Return (12-sc) | Mean Orders | Mean Collisions | Mean Msgs / ep | Mean AoI (ms) | Mean PDR | `default_ge` Ret ± std |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`R2C-MAPPO v3.1` (`E10f`, `th=0.65`)** | **`53.51`** | `6.37` | `54.7` | **`10.7`** | **`82.8`** | **`0.932`** | **`53.94 ± 0.53`** |
| 2 | `IPPO` (`No Comm`) | `52.53` | `6.12` | **`50.0`** | `0.0` | — | N/A | `52.53 ± 1.51` |
| **3** | **`R2C-MAPPO v3.2 Sparse` (`E10g`, `th=0.60`)** | **`51.97`** | **`6.41`** | `67.8` | `44.0` | `129.7` | `0.905` | `53.73 ± 4.40` |
| 4 | `TarMAC-Style MAPPO` | `49.10` | `6.26` | `69.2` | `478.7` | `103.5` | `0.878` | `48.39 ± 5.94` |
| 5 | `MAPPO` (`No Comm`) | `48.92` | `6.21` | `94.3` | `0.0` | — | N/A | `48.92 ± 1.34` |
| 6 | `Dense MAPPO` | `44.49` | `6.29` | `77.0` | `1440.0` | `112.6` | `0.766` | `44.55 ± 1.70` |
| 7 | `Heuristic-A*` | `43.68` | `4.62` | `2.4` | `0.0` | — | N/A | `43.68` |
| 8 | `IC3Net-Style MAPPO` | `39.46` | `4.75` | `68.7` | `131.7` | `82.4` | `0.878` | `39.92 ± 4.03` |
| 9 | `MA-DyRoLT-Style MAPPO` | `37.40` | `4.45` | `62.6` | `167.6` | `89.6` | `0.896` | `37.55 ± 4.71` |
| 10 | `TGN-APC-Style MAPPO` | `26.54` | `3.74` | `54.0` | `1440.0` | `126.7` | `0.766` | `28.84 ± 8.85` |

- On `best_val.pt` across all `12` scenarios (`comparisons_500k_best_val.csv`), `R2C-MAPPO v3.1 (th=0.65)` also leads **all `7` communicating algorithms** (`50.38` return, **`12.1` msgs/ep**, **`0.953` PDR**) ahead of `TarMAC` (`47.12`, `479.1` msgs), `Dense` (`44.31`, `1440` msgs), `IC3Net` (`39.56`, `40.4` msgs), `MA-DyRoLT` (`38.43`, `77.9` msgs), and `TGN-APC` (`22.58`, `1440` msgs).
- Under tight bandwidth (`bw_limited_256B`) and `combined_stress` (`final.pt`), `R2C-MAPPO v3.1 (th=0.65)` transmits only `5.5–11.0` msgs/ep with **`0.878–0.997` PDR** and **`52.26–53.17` return**, whereas `Dense` and `TGN-APC` drop to `0.250–0.464` PDR (`44.32–45.15` and `26.43–26.85` return).

### 7.2 `500K` `16`-Cell Layout × Fleet Generalization (`generalization_500k_final.csv`, `4` presets × `N=2,4,6,8`)

| Algorithm (`500K final.pt`) | 16-Cell Mean Ret | 16-Cell Mean Ord | 16-Cell Mean Coll | 16-Cell Mean Msgs | Hardest `bottleneck_N8` (Ret / Ord / Coll / Msgs) |
|---|---:|---:|---:|---:|---|
| **`R2C-MAPPO v3.1` (`th=0.65`)** | **`48.50`** | `7.03` | `99.8` | **`9.0`** | **`40.05` / `10.50` / `222.6` / `25.6`** |
| **`R2C-MAPPO v3.2 Sparse` (`th=0.60`)** | `48.28` | **`7.04`** | `107.2` | `57.5` | `35.63` / `10.00` / `266.9` / `151.1` |
| `IPPO` (`No Comm`) | `48.28` | `6.92` | **`99.5`** | `0.0` | `34.27` / `9.39` / `257.8` / `0.0` |
| `MAPPO` (`No Comm`) | `45.45` | `6.85` | `149.1` | `0.0` | `29.81` / `8.83` / `357.6` / `0.0` |
| `TarMAC-Style MAPPO` | `44.30` | `6.80` | `129.0` | `600.0` | `29.42` / `9.17` / `316.7` / `960.0` |
| `Dense MAPPO` | `36.60` | `6.75` | `141.8` | `3000.0` | `12.36` / `8.56` / `361.4` / `6720.0` |
| `MA-DyRoLT-Style MAPPO` | `33.78` | `4.86` | `108.5` | `257.1` | `23.09` / `6.83` / `265.3` / `528.3` |
| `IC3Net-Style MAPPO` | `31.72` | `4.66` | `118.3` | `417.5` | `14.94` / `5.61` / `299.7` / `1388.7` |
| `TGN-APC-Style MAPPO` | `20.04` | `4.06` | `110.6` | `3000.0` | `2.41` / `5.17` / `271.7` / `6720.0` |

On `bottleneck`, `R2C-MAPPO v3.1 (th=0.65)` automatically scales transmission from `1.39` msgs (`N=2`) -> `9.11` (`N=4`) -> `15.11` (`N=6`) -> `25.56` (`N=8`), defeating every baseline on `bottleneck_N8` in return (`40.05` vs `IPPO 34.27`, `TarMAC 29.42`), orders (`10.50`), collisions (`222.6` vs `257.8–361.4`), and communication overhead (`-97.3%` vs `TarMAC`, `-99.6%` vs `Dense`).

### 7.3 Communication-Sparsity Refinement (`E10g_v32_sparse` vs `E10f_v31`)

Training `E10g_v32_sparse` with calibrated smooth risk prior (`use_smooth_risk_urgency=True`, `trigger_risk_prior_coef=2.2`, `trigger_risk_prior_ref=0.55`, `comm_entropy_coef=0.002`) also compressed **stochastic (`STO`)** message traffic directly without inference threshold tuning:
- At `250K` (`e10g_250k.csv` vs `e10f_250k.csv`): `STO final` messages dropped **-52.3%** (`75.8` vs `158.7`) while return rose (`42.35` vs `40.95`); `DET final` dropped **-82.8%** (`14.0` vs `81.5`, `48.78` ret).
- At `500K` (`e10g_500k.csv` vs `e10f_500k.csv`): `STO final` messages dropped **-46.1%** (`91.7` vs `170.2`, `47.63 ± 1.91` ret), and `val_best_mean` reached **`48.70`** (highest across all training runs). For deterministic deployment, `R2C-MAPPO v3.1` with `trigger_eval_threshold=0.65` achieves the overall Pareto optimum (`53.51` mean 12-scenario return at `10.7` msgs/ep).
