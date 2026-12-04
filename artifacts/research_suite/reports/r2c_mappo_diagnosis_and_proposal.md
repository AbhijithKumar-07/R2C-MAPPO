# R2C-MAPPO Audit, Root-Cause Diagnosis & Pre-500K Improvement Proposal

> **Pre-Implementation Proposal Snapshot (Implemented in `R2C-MAPPO v3 / v3.1 / v3.2 Sparse`):** All approved structural fixes in this diagnosis were implemented, ablated (`E0–E10g`), and validated up to `500,736` steps (`#1` overall across 12 scenarios and 16 generalization cells). See [r2c_mappo_full_architecture_audit_and_improvement.md](r2c_mappo_full_architecture_audit_and_improvement.md) and [README.md](../../../README.md) for final outcomes.

**Date:** 2026-12-04  
**Scope:** Full architectural, training-status, ablation, and telemetry audit prior to any `500k`+ campaign  
**Repo State:** Clean on `main` (`9175755`), `pytest` verified (`75 passed, 1 warning in 28.62s`). Stage B `500k` training queues were **safely paused after checkpoint flushes**; **no RL code, baselines, or rewards have been modified**.

---

## 1. Training & Checkpoint Inventory Audit

### 1.1 Exact Status Across Stages (`100k`, `250k`, `500k`, `50k` Ablations)

| Stage / Suite | Directory | Verified Status | Checkpoint Details |
| :--- | :--- | :--- | :--- |
| **100k Archive** | `artifacts/research_suite/runs/` | **24 / 24 complete** (`101,376` steps/seed) | `best_val.pt` + `latest.pt` + `comparisons.csv` (`8` held-out eps) |
| **250k Stage A** | `artifacts/research_suite/runs_250k/` | **24 / 24 complete** (`250,368` steps/seed) | Including all `ma_dyrolt_mappo` seeds (`42, 101, 202` all `final.pt`, `best_val.pt`, `latest.pt` verified) |
| **500k Queues (Paused Safely)** | `artifacts/research_suite/runs_500k/` | **2 / 24 complete, 1 paused mid-run, 21 queued** | `ippo` `s42` & `s101` completed `500,736` (`final.pt` + `best_val.pt`); `r2c_mappo` `s42` safely paused after `upd=208` checkpoint (`319,488` steps, `val_ret=40.88`, `latest.pt` + `train_history.json` intact) |
| **50k Ablations** | `artifacts/ablation/` | **11 variants × 2 seeds** (`50,688` steps/seed) | `seeds=[42, 101]` (`ablation_summary.csv`, `ablation_results.json`) |
| **250k Held-Out Matrix** | `artifacts/research_suite/evaluation_250k/` | **In Progress (Read-Only `task-1020`)** | Evaluating all `24` `best_val.pt` checkpoints across `11` scenarios × `8` eps + `16` generalization cells |

### 1.2 Methodological Equivalence Audit
All `8` algorithms (`ippo`, `mappo`, `dense_mappo`, `ic3net_mappo`, `tarmac_mappo`, `tgn_apc_mappo`, `ma_dyrolt_mappo`, `r2c_mappo`) share:
- Identical `WarehouseEnv` (`medium`, `fleet_counts=[2, 4, 6]`, `max_steps=120`, `TRAIN_LAYOUT_SEEDS[:500]`).
- Identical validation (`VAL_LAYOUT_SEEDS[:100]`, seeds `5000..5003`) and test seeds (`TEST_LAYOUT_SEEDS[:8]`).
- Identical `WarehouseRewardConfig` and `ChannelConfig` (`gilbert_elliott`, `delay=[0,50] ms`, `bw=1024 B/step`).
- **One critical evaluation mismatch identified inside `R2C-MAPPO` itself:** Because `evaluate_policy_episodes(..., deterministic=True)` uses hard thresholding (`gate_prob >= 0.5`) and `argmax K`, while training samples stochastically (`gate_prob ≈ 0.24–0.33`), **deterministic evaluation silently turns off ~65–85% of R2C-MAPPO's communication (`30.2%` send rate during training vs `5.3%–18.1%` during deterministic eval)**.

---

## 2. Empirical Evidence: Why Original R2C-MAPPO Underperforms

### 2.1 Multi-Seed `250k` Validation & Held-Out Performance (`n=3` Seeds: `42, 101, 202`)

From `runs_250k/**/train_history.json` and direct held-out runs (`task-1020`, `task-1152`, `task-1171`):

| Algorithm | `100k` Best Val | `250k` Best Val | `250k` Last Val (`Δ Peak→End`) | `50k→100k→150k→200k→250k` Val Curve | `250k` Tail-5 Orders | `250k` Tail-5 Colls | `250k` Tail-5 Msgs | `250k` AoI (ms) | Critic EV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IPPO** | 40.64 | **46.75 ± 0.85** | 44.52 (-2.23) | `26.2 → 37.9 → 41.7 → 43.5 → 44.5` | **4.50** | 82.5 | 0.0 | 0.0 | 0.420 |
| **MAPPO (No Comm)** | 37.16 | **44.99 ± 4.23** | 42.66 (-2.33) | `10.1 → 37.2 → 37.7 → 41.9 → 42.7` | **4.39** | 103.2 | 0.0 | 0.0 | **0.578** |
| **TarMAC-MAPPO** | 38.33 | **44.18 ± 1.51** | 41.05 (-3.13) | `16.1 → 37.9 → 39.3 → 42.6 → 41.1` | **4.33** | 113.3 | 479.2 | **71.4** | 0.535 |
| **Dense MAPPO** | 23.38 | **39.33 ± 1.93** | 35.37 (-3.96) | `2.7 → 20.3 → 31.0 → 35.8 → 35.4` | **4.28** | 99.9 | 1757.6 | 89.5 | 0.552 |
| **IC3Net-MAPPO** | 26.21 | **38.14 ± 2.54** | 35.57 (-2.57) | `10.7 → 25.0 → 28.6 → 34.4 → 35.6` | 3.61 | 70.1 | 391.9 | 74.4 | 0.541 |
| **MA-DyRoLT-MAPPO** | 28.04 | **37.04 ± 3.89** | 31.93 (-5.11) | `14.5 → 24.2 → 30.2 → 32.9 → 31.9` | 3.33 | **68.6** | 213.4 | 73.5 | 0.461 |
| **R2C-MAPPO (Ours)** | 29.21 | **33.90 ± 3.49** | 28.29 (**-5.61**) | `12.1 → 24.7 → 29.3 → 31.4 → 28.3` | 3.17 | 80.3 | **139.7** | **242.4** | 0.425 |
| **TGN-APC-MAPPO** | 18.44 | **25.44 ± 7.22** | 19.19 (**-6.25**) | `-0.9 → 16.3 → 20.2 → 19.9 → 19.2` | 2.83 | 77.4 | 1757.6 | 113.4 | 0.363 |

**Held-out verification (`250k` default GE channel, `8` unseen `TEST_LAYOUT_SEEDS` × `3` training seeds, `best_val.pt` vs `final.pt`):**

| Algorithm | `best_val` Return | `final` Return (`Δ`) | Orders (`best / final`) | Collisions (`best / final`) | Msgs/Ep (`best / final`) | Mean AoI (ms) | Stale Cache Uses |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IPPO** | 48.98 ± 1.23 | **49.83 ± 0.57** (+0.85) | 5.79 / 5.92 | 63.4 / 62.8 | 0.0 / 0.0 | 0.0 | 0.0 |
| **MAPPO (No Comm)** | 48.68 ± 3.05 | **49.64 ± 3.50** (+0.96) | 5.96 / 6.04 | 78.9 / 76.2 | 0.0 / 0.0 | 0.0 | 0.0 |
| **Dense MAPPO** | 43.92 ± 2.86 | **45.33 ± 1.34** (+1.41) | 6.25 / **6.29** | 76.4 / 71.4 | 1440.0 / 1440.0 | 72.1 | 0.0 |
| **TarMAC-MAPPO** | **45.83 ± 4.29** | 45.33 ± 2.42 (-0.50) | 5.92 / 6.00 | 88.6 / 100.6 | 480.0 / 480.0 | 70.9 | 0.0 |
| **IC3Net-MAPPO** | 40.16 ± 2.06 | **40.20 ± 2.07** (+0.04) | 4.75 / 4.67 | 61.6 / 58.4 | 91.1 / **47.0** | 67.7 / 64.2 | 0.0 |
| **MA-DyRoLT-MAPPO** | 35.60 ± 5.58 | **37.76 ± 5.21** (+2.16) | 4.08 / 4.38 | 63.0 / **52.9** | 62.4 / 71.7 | 72.2 / 70.2 | 0.0 |
| **R2C-MAPPO (Ours)** | 34.04 ± 6.45 | **29.20 ± 4.99** (**-4.84**) | 3.92 / 3.21 | 72.5 / 68.8 | 50.6 / 39.6 | 213.9 / 236.6 | 139.4 / 116.9 |
| **TGN-APC-MAPPO** | 20.65 ± 5.27 | 24.34 ± 9.52 (+3.69) | 3.08 / 3.38 | 67.5 / 66.5 | 1440.0 / 1440.0 | 85.2 | **409.9** |

Notice that on **`final.pt`**, **`MA-DyRoLT-MAPPO` achieves `37.76` return, `4.38` orders, and the LOWEST collisions of all 8 algorithms (`52.9`) using only `71.7` messages and `0.0` stale reuse** — whereas **`R2C-MAPPO` is the ONLY algorithm whose `final` checkpoint regresses severely (`-4.84`)**, ranking **#7 of 8** (`best_val` and `final`), right alongside `TGN-APC-MAPPO` (#8, the only other `use_message_cache=True` model).

---

## 3. Five Diagnosed Bottlenecks (Hypotheses A–E Investigated)

### Bottleneck #1 (PRIMARY — CONFIRMED): Stale Latent Message Cache Poisoning & AoI Weight-Normalization Bug *(Hypothesis A)*

**Direct Empirical Evidence:**
1. **`50k` Ablation Cliff (`artifacts/ablation/ablation_summary.csv`):**
   - `A4_plus_adaptive_topk` (**identical to R2C-MAPPO except `use_message_cache=False`**): **`15.80`** test return, **lowest collisions `71.19`**, `AoI = 49.95 ms`.
   - `A5_plus_cache_only` (**only toggling `use_message_cache=True`**): test return collapsed **`15.80 → 3.63` (`-12.17`)**, validation crashed **`13.26 → 6.51`**, orders crashed **`1.63 → 0.63`**, collisions jumped **`71.19 → 119.94`**, `AoI` surged **`49.95 → 160.73 ms`**.
2. **`250k` Baseline Pair (`Dense MAPPO` vs `TGN-APC-MAPPO`):**
   - Both broadcast identical `1,757.6` msgs/ep (`comm_cost = 31.64`). `Dense MAPPO` (`use_message_cache=False`) achieves **`39.33`** (`4.28` orders). Turning on `use_message_cache=True, use_temporal_gru=True, use_aoi_features=True` (`TGN-APC`) crashes return to **`25.44`** (`2.83` orders, `EV=0.363`).

**Exact Code-Level Root Causes Found:**
1. **Softmax/Sum Normalization Cancels Exponential AoI Decay (`backend/app/communication/message_cache.py:231-249`):**
   ```python
   w = float(np.exp(-0.25 * est.aoi_steps) * (1.0 - 0.5 * est.uncertainty))
   ...
   w_norm = w_arr / (np.sum(w_arr) + 1e-8)
   agg_msg = np.sum(np.stack(valid_payloads, axis=0) * w_norm[:, None], axis=0)
   ```
   When sparse event-triggering leaves only 1–2 cached peer messages (all `5–10` steps old), dividing by `sum(w_arr)` forces `sum(w_norm) = 1.0` — **re-amplifying a 9-step stale vector (`w ≈ 0.06`) back to full weight `1.00`**!
2. **Stale Latent Representation Drift (`backend/app/rl/r2c/r2c_mappo.py:557, 650, 675`):**
   - Payloads transmitted and cached for up to `10` steps are neural embeddings `message_encoder(z_i^{t-Δ})`, stored as frozen NumPy vectors inside `MaskedMultiAgentRolloutBuffer.comm_contexts` (`masked_buffer.py:75`).
   - Because `comm_contexts` are detached NumPy arrays, **ZERO PPO actor gradient (`policy_loss`) flows into `message_encoder`**; `message_encoder` is updated solely via auxiliary MSE (`lambda_msg_aux=0.05`) on `latent.detach()`.
   - Direct measurement on `r2c_mappo_s42`: cosine similarity between cached `AoI = k` message payload and sender's current `message_encoder(z_i^t)` drops to **`0.827` (`AoI=2`) → `0.734` (`AoI=3`) → `0.693` (`AoI=10`)**, and `message_encoder` weights drift **`L2_rel = 35.5%`** across checkpoints (`temporal_encoder` **`31.1%`**). Under stochastic training rollouts (`STO`), **`83.3%` (`603 / 724`) of all cache hits reuse stale embeddings**!
3. **Stale-State Predictor Output Never Reaches the Actor (`backend/app/rl/r2c/r2c_mappo.py:448-461`):**
   - `AoIMessageCache` computes kinematic constant-velocity predictions `predicted_pos = p0 + v0 * aoi_steps`, `predicted_vel = v0` (`message_cache.py:185-204`) from physical `state_summary=[px, py, vx, vy]` (which NEVER suffers neural encoder drift!).
   - Yet `raw_comm_ctx` only forwards `[agg_msg (latent), mean_aoi_norm, mean_uncertainty, has_valid_cache, mean_rel]` (`r2c_mappo.py:448-461`). **`predicted_pos` and `predicted_vel` are ONLY used by sender-side `recipient_router` — they are NEVER fed to `context_projector` or `actor`!**

---

### Bottleneck #2 (CONFIRMED): Inverted Risk-Trigger Credit Assignment & Train/Eval Communication Collapse *(Hypothesis C)*

**Direct Telemetry Evidence (Measured on `runs_250k/r2c_mappo/seed_42`):**
- **`InteractionRiskEstimator` is well-calibrated:** `risk_score = 0.564` when peer distance `< 0.25` vs `0.051` when far (**`11×` separation!**).
- **Yet `RiskInfoEventTrigger` fires LESS near hazards (`gateP = 0.246` near `< 0.25` vs `0.279` far)!**
  Why? In `r2c_mappo.py:691-700`, `gate_lp` is multiplied by raw trajectory advantage `advantages`. High-risk encounters carry `safety_penalty` (`-0.25` per collision, `-0.02` near miss) plus `-0.018` comm cost, yielding **`advantages < 0`**. PPO (`g_ratio * advantages`) therefore **penalizes sending when `risk_score` is high**, inverting event triggering!
- **Severe Stochastic-vs-Deterministic Distribution Shift (`event_trigger.py:110`):**
  During training (`STO`), `gateP ≈ 0.24–0.33` produces `send = 0.302` (`zeroCtx = 0.16` with cache). During `deterministic=True` evaluation `(probs >= 0.5)`, sending plunges to **`0.108` (`s42`), `0.181` (`s101`), `0.053` (`s202`)**, leaving the actor with **all-zero communication context (`zeroCtx`) for `82%–91%` of all steps**!

---

### Bottleneck #3 (CONFIRMED): Redundant `K=0` Suppression in Adaptive Top-K & Slow Python Routing Loop *(Hypothesis B)*

**Direct Evidence:**
1. **`K = 0` Selected `70.6%–83.3%` of All Steps (`recipient_router.py:53-58, 138-140`):**
   Measured deterministic `K` counts across `2,880` robot-steps (`s42 / s101 / s202`):
   - `s42`: `K = {0: 2033, 1: 573, 2: 132, 3: 142}` (**`70.6% K=0`**)
   - `s101`: `K = {0: 2132, 1: 60, 2: 622, 3: 66}` (**`74.0% K=0`**)
   - `s202`: `K = {0: 2399, 1: 183, 2: 249, 3: 49}` (**`83.3% K=0`**)
   Having **both** `Bernoulli event_trigger` (`{0,1}`) and `count_head` (`{0,1,2,3}`) gives PPO redundant ways to dodge `-comm_p`. When `K=0` triggers (`has_rec=0`, `r2c_mappo.py:718`), `pair_scorer` receives zero gradient while `count_head` collapses toward `K=0`.
2. **`50k` Ablation (`R2_fixed_top1` vs `A6_full_r2c_mappo`):** Simply disabling adaptive `K` in favor of `fixed_k=1` (forcing `K=1` whenever triggered) **doubled `50k` return (`13.53` vs `6.37`) and orders (`2.00` vs `0.94`)** even with cache intact! And `MA-DyRoLT-MAPPO` (`use_adaptive_topk=False, fixed_k=2`) achieved **`37.04`** and **best safety (`68.6` collisions)** at `250k`.
3. **`2.0×` Training Throughput Penalty:** `r2c_mappo` runs at **`102.2 fps`** vs `203.1 fps` (`ic3net`) / `150.7 fps` (`ma_dyrolt`) largely due to Python `.tolist()` item loops inside `sample_routing` / `evaluate_routing` (`recipient_router.py:172, 228`).

---

### Bottleneck #4 (CONFIRMED): Single-Step Shuffled GRU Mismatch & Multi-Task Gradient Contention *(Hypothesis E)*

**Direct Evidence:**
1. Every `use_temporal_gru=False` baseline (`IPPO 46.75`, `MAPPO 44.99`, `TarMAC 44.18`, `Dense 39.33`) achieved both higher return and higher CTDE critic explained variance (`EV = 0.535–0.578`, lower actor entropy `0.72–0.80`) than `R2C-MAPPO` (`EV = 0.425`, `ent = 1.085`) and `TGN-APC` (`EV = 0.363`, `ent = 1.191`).
2. Inside `r2c_mappo.py:646` and `masked_buffer.py:178`, `buffer.get_generator(128)` randomly shuffles individual `(t, e, n)` frames across episodes and runs a **1-step GRU** (`temporal_encoder(obs, stale_hidden)`) without truncated BPTT chunking, while simultaneously overloading the 64D `latent` with movement PPO (`actor`), supervised hazard BCE (`risk_estimator`), and auxiliary encoder loss.
3. Also note `r2c_mappo.py:482`: **`risk_score` (`0.564 near / 0.051 far`) is computed but NOT concatenated into `actor_inp`**, wasting a cleanly calibrated collision predictor!
4. **No LR schedule & no value-loss clipping (`r2c_mappo.py:72-75, 750`)**: Constant `lr=3e-4` contributes to late regression (`best_val 34.04 → final 29.20`, `-4.84` on `R2C-MAPPO`).

---

### Bottleneck #5: Reward Structure Diagnosis *(Hypothesis D — Largely Healthy, No Weight Hacking Needed)*

Measuring actual per-episode reward components on `runs_250k` (`s42`, 6 held-out eps):
- `IPPO`: `taskR = 58.2`, `safeP = 5.2`, `effP = 1.20`, `commP = 0.00` (`ord = 6.50`)
- `Dense MAPPO`: `taskR = 54.8`, `safeP = 5.3`, `effP = 1.20`, **`commP = 6.48`** (`ord = 6.00`)
- `TarMAC-MAPPO`: `taskR = 52.8`, `safeP = 6.2`, `effP = 1.20`, `commP = 2.16` (`ord = 5.67`)
- `R2C-MAPPO`: **`taskR = 44.9`**, `safeP = 4.9`, `effP = 1.20`, `commP = 0.12` (`ord = 4.67`)

**Conclusion on Hypothesis D:** Communication penalty in `WarehouseEnv` (`0.12` in eval, `2.51` in training) is **NOT** what holds R2C-MAPPO back (`Dense MAPPO` pays `6.48`–`31.64` `commP` and still finishes `6.00` orders!). The real deficit is **`-10` to `-13` lost `taskR` (completed orders)** caused by Bottlenecks #1–#4. Therefore **we MUST NOT alter `WarehouseRewardConfig`**, keeping 100% fair reward comparability across all 8 algorithms. Only internal **policy-gradient credit assignment for the comm gate** should be decoupled from negative collision penalties!

---

## 4. Implementation Proposal (Preserving Core R2C Research Identity)

To keep all four core R2C-MAPPO contributions — **event-triggered communication, adaptive recipient selection, AoI-aware stale handling, and interaction-risk awareness** — while eliminating every proven bug:

### Proposed Changes (Strictly Scoped to `R2C-MAPPO`, Configurable via `R2CConfig` Flags)

| ID | Bottleneck Addressed | Proposed Architectural Change | Research Contribution Preserved / Strengthened | Trade-off / Risk |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **#1 Cache Poisoning & Discarded Kinematics** | **Kinematic Raw-Summary Cache + Unnormalized Freshness Scaling + Optional Fresh-Only Payload Re-encoding:**<br>1. **Stop `w / sum(w)` re-normalization (`message_cache.py`)**: Scale aggregated latent payload by **absolute bounded freshness** `alpha_i = mean_or_max(exp(-decay * aoi))`, so stale payloads decay toward `0` instead of saturating at weight `1.0`.<br>2. **Expose Stale-Predicted Relative Kinematics (`raw_comm_ctx`)**: Encode cached constant-velocity neighbor predictions `[(pred_pos_j - pos_i)/sensor_range, (pred_vel_j - vel_i)/2v_max, aoi_norm_j, uncertainty_j]` aggregated via risk/AoI attention directly into `StaleStateContextProjector`! Because `state_summary` (`px,py,vx,vy`) is invariant across neural updates, stale predictions remain physically consistent across PPO updates (`0%` encoder drift!) and drop stale TTL max age to `cache_max_age_steps=5` (`0.25s`).<br>3. Flag-gated comparison of: `(a)` unnormalized decay + kinematic fusion (`stale_latent_decay`), `(b)` raw-obs neighbor cache with **fresh current `message_encoder` re-encoding**, `(c)` cache invalidation / EMA target encoder (`tau=0.05`), `(d)` `use_message_cache=False`. | Directly fulfills **AoI-aware stale-state estimation**: physical CV extrapolation now actually informs the movement actor instead of being discarded, while stale latent noise smoothly decays! | Slightly increases `StaleStateContextProjector` input width (`+8` kinematic/summary dims); requires backwards-compatible checkpoint loader fallback (`v2` vs `v3` schemas). |
| **C2** | **#2 Gate Inversion & Train/Eval Shift** | **Risk-Residual Event Trigger + Comm Advantage Shaping (`event_trigger.py`, `r2c_mappo.py`):**<br>1. Combine learned trigger logits with a **calibrated residual risk prior** (`logit = net(inp) + beta_risk * (risk_score - 0.35)` or minimum risk override when `risk_score > 0.55`), ensuring high-risk encounters trigger rather than invert (`gate_near > gate_far`).<br>2. **Decouple trigger PPO advantage** using clean comm-efficiency/risk-weighted advantage (instead of letting negative collision penalties punish sending when `risk` is high!) and match stochastic threshold / Gumbel-top-1 or calibrated eval temperature (`eval_threshold` or expected rate) so `zeroCtx` does not jump from `16%` -> `91%` at eval! | Restores genuine **risk- and info-aware event-triggered communication** (only sends when risk or novelty warrants it, ~10–25% comm rate instead of 100%). | Adding `beta_risk` prior could increase comm frequency slightly (`~150 → ~250` msgs/ep), still `5–10×` below Dense (`1,757`) & `2–3×` below TarMAC (`479`). |
| **C3** | **#3 `K=0` Collapse & Slow Python Router** | **Minimum `K >= 1` When Triggered + Vectorized Gumbel/Categorical Routing (`recipient_router.py`):**<br>1. Restrict adaptive `count_head` to `K in {1..K_max}` whenever `event_trigger` fires (`K=0` is solely the event trigger's job!), eliminating double suppression.<br>2. Replace `.tolist()` Python loops in `sample_routing`/`evaluate_routing` with vectorized tensor `scatter_` masking -> fixes the `2×` FPS slowdown (`102 → ~175 fps`). | Preserves **adaptive Top-K reliability-aware routing** (`K=1` in low density, `K=2..3` in congestion) cleanly separated from trigger timing. | None if gated by `router_min_k_when_triggered: int = 1` flag (preserving original `0` for `v2` reproduction). |
| **C4** | **#4 Shuffled GRU Mismatch, Unused `risk_score`, & Optimizer Drift** | **Sequence-Chunked BPTT (or Residual Observation Backbone) + Expose `risk_score` to Actor + Cosine LR / Value Clip (`r2c_mappo.py`, `masked_buffer.py`):**<br>1. Test clean **MLP+Skip (`use_temporal_gru=False`)** vs **chunked T-BPTT (`seq_len=16` sequence minibatches in `MaskedMultiAgentRolloutBuffer`)** with isolated `use_risk_estimator=True` vs `False`.<br>2. Concatenate calibrated `[risk_score, risk_uncertainty]` directly into `actor_inp` (`actor` can slow/steer proactively around hazards).<br>3. Add optional cosine LR annealing + PPO value clipping (`clip_vloss=True`) for `R2C-MAPPO` stability (`best_val` vs `final` gap). | Fixes temporal representation corruption and directly leverages Component 1b (`InteractionRiskEstimator`) in control! | Sequence minibatches increase code surface in `masked_buffer.py` if T-BPTT outperforms residual MLP; ablations will tell us which is cleaner and stronger. |

### Exact Files & Modules Requiring Modification (Only After Approval, on a New Git Branch)
1. `backend/app/communication/message_cache.py` — bounded freshness attenuation (`no sum-to-1 re-normalization` under flag `normalize_weights=False`), risk/freshness weighted predicted kinematics (`pred_rel_pos`, `pred_vel`), optional raw-feature caching for fresh re-encoding.
2. `backend/app/rl/r2c/stale_state_estimator.py` — fuse predicted neighbor kinematics + explicit AoI/uncertainty reliability features into `StaleStateContextProjector`; optional EMA/target encoder support in `R2CMessageEncoder`.
3. `backend/app/rl/r2c/event_trigger.py` — residual risk logit / causal utility calibration, match eval thresholding / optional cooldown.
4. `backend/app/rl/r2c/recipient_router.py` — vectorized `scatter_` masking (speedup) + `min_k_when_triggered=1` flag (`{1..K_max}`).
5. `backend/app/rl/r2c/r2c_mappo.py` — add backwards-compatible `R2CConfig` flags (`schema_version="r2c_mappo_v3"`, preserving `"r2c_mappo"`/`v2` defaults or flag-selectable `r2c_mappo_v3` vs `v2`), actor risk input, decoupled trigger/comm gradient, optional seq-BPTT & LR decay/vloss clip. *(All 7 baseline presets untouched!)*
6. `backend/app/rl/common/masked_buffer.py` — only if Stage 1 ablation confirms sequence-chunked BPTT beats clean residual MLP (add `get_sequence_generator(chunk_len=16)`).
7. `backend/app/rl/trainers/r2c_trainer.py` & `backend/app/evaluation/suite.py` & `backend/app/core/simulation_manager.py` — pass new cache config flags cleanly so **training, evaluation, and Digital Twin inference remain 100% parity-locked**.
8. `backend/tests/test_r2c_mappo.py`, `backend/tests/test_channel_and_aoi.py` — add unit tests for unnormalized freshness decay, kinematic raw cache re-encoding, trigger risk monotonicity (`gate_high_risk >= gate_low_risk`), `K >= 1` when triggered, GRU sequence reset, and `v2`/`v3` checkpoint loading.

---

## 5. Controlled Ablation Plan & Compute Budget (Before Full 500K)

### Proposed Controlled One-Factor Experiments (`50k` Screening @ 3 Seeds `[42, 101, 202]`, `~8 min` each)

| Step | Variant ID | Single Factor Changed vs Base | Question Answered |
| :---: | :--- | :--- | :--- |
| **0** | `V0_orig` *(ref)* | Existing `R2C-MAPPO` (`runs/` & `runs_250k/`) | Baseline reference (`29.21` @ 100k, `33.90` @ 250k) |
| **1** | `E1_no_cache` | `use_message_cache=False` only (100% identical rest of R2C) | Confirms isolating cache removal impact cleanly at 50k/3 seeds |
| **2** | `E2_kinematic_decay_cache` | Fix `w_norm` normalization bug + feed CV predicted kinematics to actor + `max_age=5` | Does AoI-decayed CV kinematic cache fix cache poisoning while preserving AoI staleness handling? |
| **3** | `E3_raw_reencode_cache` | Cache raw sender obs features + re-encode with *current* `message_encoder` at consumption | Does removing encoder-drift stale payloads beat frozen latent vectors? |
| **4** | `E4_ema_target_cache` | Target/EMA `message_encoder` (`tau=0.05`) + invalidation after large updates | Does target-network stabilization alone fix stale cache drift? |
| **5** | `E5_routing_k1_vec` | From best cache variant + `K in {1..3}` (disallow `K=0` when triggered) & vectorized router | Does eliminating `K=0` double suppression fix order throughput without communication bloat? |
| **6** | `E6_risk_gate` | From best above + residual risk-prior gate + decoupled trigger objective + actor risk input | Does restoring `gate_near > gate_far` improve both collisions and orders? |
| **7** | `E7_temporal_bptt_vs_mlp` | Test `T-BPTT (chunk=16)` vs `use_temporal_gru=False` (+ LR cosine decay & value clip) | Does fixing shuffled 1-step GRU (or removing GRU) recover MAPPO/TarMAC-level critic `EV` (`~0.55+`) and late-stage stability? |
| **8** | `E8_combined_best` | Combine only independently validated winners -> compare **3 seeds @ 100k** vs Original R2C & Top Baselines (`IPPO`, `MAPPO`, `TarMAC`, `Dense`, `MA-DyRoLT`, `IC3Net`) | Gate check on unseen stress tests (`bw_limited_256B`, `combined_stress`, `bottleneck N=8`, `best_val` & `final`) before ANY `500k` campaign! |

### Empirical Compute & Time Estimate (`i7-12650H / RTX 3070 Ti Laptop`, Max 2 Workers)
- Vectorized Python env rollouts + CPU PyTorch currently run at `102 fps` (Original R2C) → `~150–185 fps` after vectorizing `recipient_router`.
- **Phase A (`E1..E7` ablations @ `50k`, `3` seeds each = `21` runs):** `21 × ~5–7 min ÷ 2 workers` ≈ **`~1.1 – 1.4 hours`**.
- **Phase B (`E8_combined_best` validation @ `100k–150k`, `3` seeds + full stress eval):** **`~45 minutes`**.
- **Phase C (Full `500k` campaign — ONLY after second user gate approval):** `8 algos × 3 seeds` (`ippo` 2 seeds already done, baselines already at `250k` needing `~25–30 min` per seed to reach `500k`, improved `R2C-MAPPO` needing `~45 min` per seed from `0 → 500k`) ≈ **`~5.5 – 6.5 hours`** wall time (`~2` concurrent workers).

---

**READY FOR YOUR REVIEW:** I have **stopped** all new training and code edits here and am waiting for your explicit approval before:
1. Creating a dedicated feature branch (preserving `main`, all 7 baselines, and all `100k`/`250k`/`500k` artifacts),
2. Implementing changes under controlled flags (`E1–E8`), and
3. Running the controlled ablation validation suite prior to any `500k` campaign.
