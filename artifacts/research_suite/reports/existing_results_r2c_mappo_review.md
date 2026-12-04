# Existing Experimental Results & Scientific Evidence Review for R2C-MAPPO (`Phase 0`)

> **Historical Phase 0 Baseline Review (`100K` Archive & Single-Seed `250K` `v2`):** Preserved for traceability prior to the matched `250K`, `v3/v3.1/v3.2` ablation, and complete `500K` campaigns. For final **`500K` `v3.1/v3.2 Sparse`** outcomes, see [r2c_mappo_full_architecture_audit_and_improvement.md](r2c_mappo_full_architecture_audit_and_improvement.md) and [README.md](../../../README.md).

**Prepared:** 2026-12-03  
**Repository State (at review time):** Git `main` (`bf33891`, clean working tree), **before** any 250K/500K training or `v3` implementation edits.  
**Purpose:** Evidence-based audit of whether existing `100k`, `250k` (`seed=42` only), and `50k` ablation results justify claiming R2C-MAPPO superiority over all seven baseline algorithms prior to committing ~12M steps of 500k compute.

---

## 1. Existing Project and Training Status

Inspection of `git log`, `artifacts/`, `backend/experiments.db`, and `train_history.json` confirms the exact state reported in Part 2:

- **Code & Integration:** Latest commit `bf33891` (`Add ma_dyrolt_mappo and auto-matched checkpoint selection to /simulation UI`) cleanly integrates all 8 continuous algorithms (`ippo`, `mappo`, `dense_mappo`, `ic3net_mappo`, `tarmac_mappo`, `tgn_apc_mappo`, `ma_dyrolt_mappo`, `r2c_mappo`). Prior QA recorded `75 passed` backend pytest cases and clean TypeScript/Next.js 15 build (`11/11` routes).
- **Matched-Budget Stage 1 (`100k` target):** All `8` algorithms × `3` seeds (`42, 101, 202`) = `24` runs trained on CPU (`num_envs=12, rollout_steps=128, max_steps=120, fleet_counts=[2,4,6], layout=medium, channel=gilbert_elliott, delay=(0,50), bandwidth=1024`) to **`101,376` exact steps/seed** (`66` PPO updates).
- **Unmatched Stage 2 (`250k` extension):** **Only** `r2c_mappo` `seed=42` was extended via `--resume-from` to **`250,368` exact steps** (`updates 67..163`, `artifacts/extended_250k/r2c_mappo_s42/`). `r2c_mappo` seeds `101` & `202` and all `21` baseline runs remain at **`101,376` steps**.
- **Component Ablation (`50k` target):** All `11` variants × `2` seeds (`42, 101`) = `22` runs trained to **`50,688` exact steps/seed** (`artifacts/ablation/`).
- **SQLite Persistence:** `backend/experiments.db` contains `30` `Experiment` rows (`24` completed 100k runs + `6` legacy `comm_mappo`/`random` rows), `27` `EvaluationResult` rows, `24` `ModelCheckpoint` rows, and `1,590` `TrainingMetric` rows. *(Two scratch folders from earlier sanity checks, `artifacts/sanity_r2c_12k` and `artifacts/verify_r2c`, also remain on disk outside git.)*

---

## 2. Exact Checkpoint Inventory & Resumability Status

Direct `torch.load(..., map_location="cpu", weights_only=False)` inspection of every `best_val.pt` and `latest.pt` under `artifacts/research_suite/runs/` and `artifacts/extended_250k/`:

| Algorithm | Seed 42 `best_val` / `latest` Steps | Seed 101 `best_val` / `latest` Steps | Seed 202 `best_val` / `latest` Steps | `latest.pt` Size (B) | Opt / Sched / RNG | Schema |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ippo` | `98,304` / `101,376` | `86,016` / `101,376` | `98,304` / `101,376` | `764,710` | `True / False / False` | `r2c_mappo_v2` |
| `mappo` | `101,376` / `101,376` | `101,376` / `101,376` | `101,376` / `101,376` | `830,758` | `True / False / False` | `r2c_mappo_v2` |
| `dense_mappo` | `98,304` / `101,376` | `98,304` / `101,376` | `98,304` / `101,376` | `878,842–906` | `True / False / False` | `r2c_mappo_v2` |
| `ic3net_mappo` | `98,304` / `101,376` | `98,304` / `101,376` | `98,304` / `101,376` | `1,150,788` | `True / False / False` | `r2c_mappo_v2` |
| `tarmac_mappo` | `98,304` / `101,376` | `101,376` / `101,376` | `101,376` / `101,376` | `878,842–906` | `True / False / False` | `r2c_mappo_v2` |
| `tgn_apc_mappo` | `101,376` / `101,376` | `98,304` / `101,376` | `86,016` / `101,376` | `1,126,842–906` | `True / False / False` | `r2c_mappo_v2` |
| `ma_dyrolt_mappo` | `98,304` / `101,376` | `73,728` / `101,376` | `86,016` / `101,376` | `1,198,680` | `True / False / False` | `r2c_mappo_v2` |
| `r2c_mappo` (100k) | `98,304` / `101,376` | `101,376` / `101,376` | `98,304` / `101,376` | `1,222,626` | `True / False / False` | `r2c_mappo_v2` |
| `r2c_mappo` (250k, s42) | `184,320` / **`250,368`** | — | — | `1,222,626` | `True / False / False` | `r2c_mappo_v2` |

**Critical Resumability Caveat:** `latest.pt` saves network weights, `actor_optimizer` / `critic_optimizer` / `comm_optimizer` states, `obs_rms` (`mean/var/count`), `total_steps`, and `total_episodes`. However, **neither LR scheduler state nor Python/NumPy/Torch RNG states nor environment rollout state are saved** (`sched=False, rng=False`). `obs_rms.count` at `101,376` steps is `398,544.0` (s42), `405,360.0` (s101), `413,376.0` (s202); for `250k` s42, `obs_rms.count=724,320.0` (`best_val.pt`, 184k) and latest `total_steps=250,368` (`total_episodes=88,260`). Notice also `r2c_mappo` `best_val.pt` checkpoints are strictly validation-selected and should **never** be used as resume targets when `latest.pt` exists.

---

## 3. Existing Matched `100k` Comparison (`N=4`, `medium`, `11` Scenarios × `3` Seeds)

Source: [comparisons.csv](../comparisons.csv) (`3` seeds × `8` held-out `TEST_LAYOUT_SEEDS` = `24` rollouts/cell; `max_steps=120`).

### 3.1 Aggregate Cross-Scenario Summary (Mean across all 11 network scenarios)

| Rank (Return) | Model | Mean Return `[Min, Max]` (Med) | Mean Orders | Collisions / Ep (`Rate/1k`) | Msgs / Ep | Mean PDR | Queue Drops (Mean / Max at 256B) | Mean AoI (ms) | Pred Error |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref* | `Heuristic-A*` *(global A\*)* | `43.68` `[43.68, 43.68]` (`43.68`) | `4.62` | **`2.38`** (`4.9`) | `0.0` | `N/A` | `0.0` | `0.0` | `0.0000` |
| **1** | **`IPPO`** *(no comm)* | **`43.71`** `[43.71, 43.71]` (`43.71`) | **`5.38`** | `86.46` (`180.1`) | `0.0` | `N/A` | `0.0` | `0.0` | `0.0000` |
| **2** | **`TarMAC-Style MAPPO`** | `39.54` `[38.11, 40.76]` (`39.58`) | `5.28` | `95.11` (`198.2`) | `478.6` | `0.877` | `9.7` / `107.0` | `106.5` | `0.0000` |
| **3** | **`MAPPO (No Comm)`** | `39.37` `[39.37, 39.37]` (`39.37`) | `5.04` | `105.75` (`220.3`) | `0.0` | `N/A` | `0.0` | `0.0` | `0.0000` |
| **4** | **`IC3Net-Style MAPPO`** | `30.33` `[29.75, 30.90]` (`30.27`) | `3.35` | `71.22` (`148.4`) | **`14.0`** | `0.883` | `0.0` / `0.0` | `33.1` | `0.0000` |
| **5** | **`R2C-MAPPO (Ours, 100k)`** | `29.59` `[28.87, 30.06]` (`29.54`) | `3.28` | `72.40` (`150.8`) | `17.5` | `0.902` | **`0.0` / `0.0`** | `205.8` | `0.1058` |
| **6** | **`MA-DyRoLT-Style MAPPO`** | `27.00` `[25.29, 28.47]` (`27.14`) | `3.02` | `72.04` (`150.1`) | `30.5` | `0.904` | `0.2` / `2.3` | `56.0` | `0.0000` |
| **7** | **`Dense MAPPO`** | `24.79` `[22.61, 27.50]` (`25.00`) | `4.08` | `118.35` (`246.6`) | `1440.0` | `0.753` | `187.5` / `1067.0` | `116.2` | `0.0000` |
| **8** | **`TGN-APC-Style MAPPO`** | `14.49` `[13.11, 17.29]` (`14.61`) | `2.25` | **`65.99`** (`137.5`) | `1440.0` | `0.753` | `185.7` / `1067.0` | `129.2` | `0.0706` |

### 3.2 Key Stress-Condition Slice (`ideal`, `bw_limited_256B`, `burst_ge`, `combined_stress`)

- `ideal`: `IPPO 43.71`, `TarMAC 40.26`, `MAPPO 39.37`, `IC3Net 29.75`, **`R2C-MAPPO 29.34 ± 5.21`**, `MA-DyRoLT 27.03`, `Dense 25.38`, `TGN-APC 14.78`.
- `bw_limited_256B`: `Dense MAPPO` (`23.91`, `PDR=0.250`, `1,067` q-drops, `211.2ms` lat), `TGN-APC` (`14.11`, `PDR=0.250`, `1,067` q-drops), `TarMAC` (`38.11`, `PDR=0.750`, `107` q-drops), `MA-DyRoLT` (`26.66`, `PDR=0.981`, `2.3` q-drops), whereas **`R2C-MAPPO` (`29.26`, `PDR=1.000`, `0` q-drops, `2.3ms` lat)** and **`IC3Net` (`29.91`, `PDR=1.000`, `0` q-drops, `1.7ms` lat)** suffer zero queue congestion.
- `combined_stress`: **`R2C-MAPPO` (`29.99 ± 6.00`, `3.38` ord, `14.2` msgs, `PDR=0.727`)** slightly leads `Dense` (`23.76`), `TGN-APC` (`14.95`), and `MA-DyRoLT` (`27.39`), matches `IC3Net` (`30.12`, though `IC3Net` drops to `PDR=0.607`), and trails `IPPO` (`43.71`), `MAPPO` (`39.37`), and `TarMAC` (`38.15`).

---

## 4. Separate Analysis of R2C-MAPPO `250k` Seed-42 Result

Source: [evaluation_summary.csv](../../extended_250k/evaluation_summary.csv) & `artifacts/extended_250k/r2c_mappo_s42/train_history.json`:

- **Progression (`seed=42`, `101k -> 250k`):**
  - Validation return rose from `29.20` (`upd=64, val_ord=3.00`) -> `35.57` (`upd=108, val_ord=3.67`) -> peak **`36.25` (`upd=120, step=184,320, val_ord=3.33`)**, then settled at `32.45–34.06` (`upd 132–163`), while final-window training return climbed to `37.05` (`3.90` orders/ep, `119.8` msgs/ep).
  - On held-out `TEST_LAYOUT_SEEDS` (`8` eps, `N=4`), `R2C-MAPPO-250k` outperformed `R2C-MAPPO-100k` (`seed=42` same checkpoint family) across **every** stress scenario:
    - `ideal`: Return `35.35 -> 40.08` (`+4.73`), Orders `4.25 -> 4.625` (matching `Heuristic-A*` `4.625`).
    - `delay_50ms`: Return `34.27 -> 40.30` (`+6.03`), Orders `4.00 -> 4.75` (exceeding `Heuristic-A*` `4.625`), Collisions `73.25 -> 68.63`.
    - `loss_30pct`: Return `35.03 -> 39.80` (`+4.77`), Orders `4.25 -> 4.625`, Collisions `79.38 -> 66.63`.
    - `combined_stress`: Return `36.44 -> 39.48` (`+3.04`), Orders `4.38 -> 4.625`, Collisions `78.50 -> 72.88`.
    - `fleet_8` (`N=8`, ideal): Return `24.53 -> 28.87` (`+4.34`), Orders `6.75 -> 7.125` (exceeding `Heuristic-A*` `7.00`), Collisions **`226.00 -> 177.25` (`-21.6%`)**.
- **Critical Confounder Warning:**
  1. `seed=42` was already above the 3-seed R2C mean at 100k (`35.35` vs 3-seed mean `29.34`, `s101/s202` DB returns `22.18/28.71` vs `s42` `38.63`).
  2. All 7 baselines were still improving sharply between 50k and 100k (`slope_50_100 = +11.07` to `+27.02`). Therefore `40.08` at `250k` **cannot** be compared cleanly against `100k` `IPPO`/`TarMAC`/`MAPPO` (`39.37–43.71`) to claim algorithmic dominance. It proves **R2C-MAPPO scales strongly with longer training**, not that it beats 250k baselines.

---

## 5. Pairwise Comparison Against Each of the 7 Baselines (Matched `100k`)

1. **vs. `IPPO` (`+14.12` ret / `+2.10` ord ahead of R2C):** `IPPO` dominates return (`43.71` vs `29.59`) and orders (`5.38` vs `3.28`) across all 11 scenarios (`0` comm cost, single-head MLP converges fast because 47-dim local obs includes waypoint + nearest peers + 8-ray LiDAR). R2C has lower mean collisions (`72.40` vs `86.46`, `-16.3%`).
2. **vs. `MAPPO (No Comm)` (`+9.78` ret / `+1.76` ord ahead of R2C):** `MAPPO` strongly leads 100k return (`39.37` vs `29.59`) and orders (`5.04` vs `3.28`), while R2C reduces collisions by **`31.5%`** (`72.40` vs `105.75`).
3. **vs. `TarMAC-Style MAPPO` (`+9.95` ret / `+2.00` ord ahead of R2C):** `TarMAC` leads 100k return (`39.54` vs `29.59`) and orders (`5.28` vs `3.28`) with lower cross-seed variance (`std 1.9–5.0`), whereas R2C cuts collisions by **`23.9%`** (`72.40` vs `95.11`), cuts messages by **`96.3%`** (`17.5` vs `478.6`), and eliminates `bw_limited_256B` queue drops (`0` vs `107`).
4. **vs. `IC3Net-Style MAPPO` (`+0.74` ret / `+0.07` ord ahead of R2C):** Statistically tied at 100k (`29.59` vs `30.33`, `p = 0.89–0.99`), with `IC3Net` using slightly fewer messages (`14.0` vs `17.5`) and collisions (`71.22` vs `72.40`). R2C has notably tighter cross-seed validation stability (`val_ret` std `±3.42` vs `±8.19`) and higher PDR under `burst_ge`/`combined_stress` (`0.800/0.727` vs `0.527/0.607`). **Currently the closest baseline — R2C has not yet separated cleanly from IC3Net in task throughput or return at 100k.**
5. **vs. `MA-DyRoLT-Style MAPPO` (`R2C +2.59` ret / `+0.26` ord ahead):** R2C beats `MA-DyRoLT` on mean return (`29.59` vs `27.00`), orders (`3.28` vs `3.02`), and message efficiency (`17.5` vs `30.5`, `-42.6%`) with equal safety (`72.40` vs `72.04` coll) and much lower seed variance (`val_ret` std `±3.42` vs `±10.72`), though paired t-tests at `n=3` are non-significant (`p = 0.37–0.79`).
6. **vs. `Dense MAPPO` (`R2C +4.80` ret ahead, `Dense +0.80` ord ahead):** R2C clearly improves net return (`29.59` vs `24.79`, `p=0.0050` at `delay_100ms`), safety (`72.40` vs `118.35`, **`-38.8%` collisions**), messages (`17.5` vs `1,440`, **`-98.8%`**), and `bw_limited_256B` PDR (`1.000` vs `0.250`), though `Dense MAPPO` still delivers more raw orders (`4.08` vs `3.28`) when unpenalized for comm/collisions.
7. **vs. `TGN-APC-Style MAPPO` (`R2C +15.10` ret / `+1.03` ord ahead):** R2C decisively outperforms `TGN-APC` (`p = 0.0003–0.0277` across all 5 tested stress conditions) with `98.8%` fewer messages (`17.5` vs `1,440`), though `TGN-APC` had slightly lower collision count (`65.99`, likely partly due to moving slower / completing fewer pickups).

---

## 6. Productivity Analysis (`100k` Matched & DB Metrics)

- **Orders Completed & Throughput (`comparisons.csv`, `N=4, max_steps=120`):**
  `IPPO` (`5.38` ord, `44.79/1k`) ≈ `TarMAC` (`5.28`, `44.03/1k`) > `MAPPO` (`5.04`, `42.01/1k`) > `Dense MAPPO` (`4.08`, `34.03/1k`) > `IC3Net` (`3.35`, `27.95/1k`) ≈ **`R2C-MAPPO` (`3.28`, `27.32/1k`)** > `MA-DyRoLT` (`3.02`, `25.19/1k`) > `TGN-APC` (`2.25`, `18.78/1k`).
- **Orders Per Robot (`N=4`):** `0.82` for 100k `R2C-MAPPO` (rising to `1.16` at 250k `s42`, matching `Heuristic-A*`'s `1.16`), vs `1.34` (`IPPO`) and `1.32` (`TarMAC`).
- **Mean Order Completion Time (`backend/experiments.db` `EvaluationResult`, 5 eps on training channel):**
  `IPPO`: **`68.87`**, `TarMAC`: **`71.20`**, `MAPPO`: `72.90`, `Dense`: `75.72`, `IC3Net`: `76.26`, **`R2C`: `77.33`**, `TGN-APC`: `88.40`, `MA-DyRoLT`: `88.82` steps.
- **Unavailable Productivity Metrics:** Median completion time, P95 completion time, and variable episode makespan (fixed `max_steps=120`) are **not recorded**.

---

## 7. Robot Coordination Analysis

- At `100k`, single-robot local navigation dominates `N=4` productivity: `IPPO` and `MAPPO` achieve higher order throughput without inter-robot messaging, demonstrating that on open/medium layouts, local `47`-dim observations (which already encode goal displacement + next A\* waypoint + 8-ray LiDAR + nearest peers) suffice for high-speed pickups.
- However, communication + risk gating reduces interference: every risk/gate/cache-equipped model (`TGN-APC` `65.99`, `IC3Net` `71.22`, `MA-DyRoLT` `72.04`, `R2C-MAPPO` `72.40`) incurs substantially fewer collisions than dense/un-gated policies (`MAPPO` `105.75`, `TarMAC` `95.11`, `Dense` `118.35`).
- **Unavailable Coordination Metrics:** Robot utilization %, idle time %, total distance travelled, distance per completed order, task allocation efficiency, workload imbalance, and navigation success rate are **not tracked** in `WarehouseEnv` or evaluation artifacts.

---

## 8. Safety Analysis

- **Observed Collision Counts & Rates (`N=4, 120 steps = 480 robot-steps/ep`):**
  - `Heuristic-A*`: `2.38` (`4.95/1k`)
  - `TGN-APC`: `65.99` (`137.5/1k`)
  - `IC3Net`: `71.22` (`148.4/1k`)
  - `MA-DyRoLT`: `72.04` (`150.1/1k`)
  - **`R2C-MAPPO (100k)`**: **`72.40`** (`150.8/1k`, down to `65.88–76.88` at 250k `s42`)
  - `IPPO`: `86.46` (`180.1/1k`)
  - `TarMAC`: `95.11` (`198.2/1k`)
  - `MAPPO`: `105.75` (`220.3/1k`)
  - `Dense MAPPO`: `118.35` (`246.6/1k`)
- **Critical Gap:** All RL policies still incur **28×–50× more step-level collisions** than `Heuristic-A*` (`66–118` vs `2.38` collisions/ep), partly because continuous collision steps accrue without terminal termination and repulsion/yield margins remain coarse at 100k–250k.
- **Unexported Safety Metrics:** `total_near_misses`, `deadlock_steps`, and `min_inter_robot_dist` are computed in `suite.py` (`evaluate_policy_episodes`) but omitted from `comparisons.csv` and `research_results.json`. Deadlock recovery rate and safety constraint violation rates are **unavailable**.

---

## 9. Communication Analysis

- **Message Volume & Bandwidth Efficiency:**
  - Broadcast policies (`Dense MAPPO`, `TGN-APC`) transmit `1,440.0` msgs/ep (`115.2 kB/ep` at `80 B/pkt`), saturating `bw_limited_256B` and dropping **`1,067` packets/ep in queue (`PDR = 0.250`)**.
  - Fixed Top-1 (`TarMAC`) transmits `478.6` msgs/ep (`38.3 kB/ep`), dropping `107` packets/ep in `bw_limited_256B` (`PDR = 0.750`).
  - Sparse gated policies eliminate bandwidth saturation completely: **`R2C-MAPPO` (`17.5` msgs/ep, `1.40 kB/ep`, `-98.8%` vs Dense)** and `IC3Net` (`14.0` msgs/ep) maintain **`PDR = 1.000`** with **`0.0` queue drops** under `256 B/step`.
- **Reliability & AoI Trade-off:**
  - Across all 11 scenarios, `R2C-MAPPO` achieves `mean PDR = 0.902` (higher than `Dense/TGN-APC` `0.753`, `TarMAC` `0.877`, and `IC3Net` `0.883`), zero TTL expirations (`expired_msgs = 0.0`), and active stale-state prediction (`pred_error = 0.0958–0.1415` world units across `201–312 ms` AoI).
  - **Negative Signal to Note:** Because `R2C-MAPPO` gates infrequently (~`2–3%` eval comm rate) while holding cache entries for up to `10` steps (`500 ms`), its `mean_aoi_ms` is **`205.8 ms`** (`4×–6×` staler than uncached `IC3Net` `33.1 ms` / `MA-DyRoLT` `56.0 ms` which only report fresh-step arrivals).
- **Unexported Communication Metrics:** `p95_latency_ms`, `p95_aoi_ms`, `stale_uses`, `cache_hits`, and `cache_misses` are recorded in `ChannelMetrics.to_dict()` (not exported to `comparisons.csv`); stale-message ratio was only observed in ad-hoc live simulation (`73/110 = 66.4%` at 20 steps).

---

## 10. Computational Efficiency & RL Learning Dynamics Analysis

- **Throughput & Model Footprint:**
  - Checkpoint weight sizes reflect parameter growth: `IPPO` (`765 KB`), `MAPPO` (`831 KB`), `Dense/TarMAC` (`879 KB`), `TGN-APC` (`1,127 KB`), `IC3Net` (`1,151 KB`), `MA-DyRoLT` (`1,199 KB`), `R2C-MAPPO` (`1,223 KB`).
  - Throughput on `i7-12650H` (`12` CPU envs): **148.5 sps** vs CUDA **97.5 sps** (`WarehouseEnv` Python bottleneck + CPU↔GPU latency for small batches). Per-seed 100k wall times observed earlier ranged ~`379–678s` (`ippo`/`tarmac`) vs `696–773s` (`r2c_mappo`) vs `973–1011s` (`tgn_apc`/`ma_dyrolt` under concurrent load).
- **RL Convergence & Training–Validation Gap (`train_history.json`):**
  - **Every algorithm is still improving steeply at `101,376` steps (`slope_50_100` in `val_return`):** `MAPPO +27.02`, `TarMAC +22.23`, `Dense +20.64`, `TGN-APC +19.20`, **`R2C-MAPPO +17.16`**, `IC3Net +15.55`, `IPPO +13.68`, `MA-DyRoLT +11.07`.
  - **Validation > Training Return (`val-train_gap = +5.2` to `+14.2`):** Training runs noisy stochastic policies across mixed fleet sizes (`2, 4, 6`), while validation evaluates deterministically (`deterministic=True`) on fixed `N=4` `VAL_LAYOUT_SEEDS`.
  - **Critic Loss Still High (`5.01–7.71`):** Global value estimation has not fully settled at 100k; explained variance is **unavailable** (not logged in `train_history.json`).
  - **Unavailable Efficiency Metrics:** Per-step inference latency (mean/P95 ms), peak inference RAM/VRAM telemetry, and runtime inference failure counters are not logged in evaluation CSVs.

---

## 11. Ablation Analysis (`50,688` Steps × `2` Seeds `[42, 101]`)

Source: [ablation_summary.csv](../../ablation/ablation_summary.csv) & [ablation_results.json](../../ablation/ablation_results.json).

| Variant | Return (Mean ± Std, 95% CI) | Orders | Collisions | Msgs/Ep | PDR | AoI (ms) | Modules Active Beyond MAPPO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `A0_mappo_no_comm` | `16.59 ± 6.34` (`±8.78`) | `2.13` | `124.25` | `0.0` | `N/A` | `0.0` | None |
| `A1_dense_mappo` | `9.57 ± 1.91` (`±2.65`) | `1.81` | `101.38` | `1440.0` | `0.874` | `81.5` | Un-gated broadcast |
| **`A2_event_trigger`** | **`27.35 ± 5.60`** (`±7.76`) | **`3.38`** | `113.56` | `29.6` | `0.868` | `45.0` | Event trigger + broadcast |
| `A3_plus_risk_temporal` | `22.47 ± 2.21` (`±3.06`) | `2.63` | `87.06` | `12.0` | `0.777` | `47.2` | `+ GRU + Risk` |
| `A4_plus_adaptive_topk` | `15.80 ± 9.08` (`±12.58`) | `1.63` | **`71.19`** | `15.6` | `0.882` | `49.9` | `+ Adaptive Top-K + LinkRel` |
| `A5_plus_cache_only` | `3.63 ± 2.47` (`±3.42`) | `0.63` | `119.94` | `23.6` | `0.880` | `160.7` | `+ Cache` *(no AoI weight/pred)* |
| `A6_full_r2c_mappo` | `6.37 ± 5.03` (`±6.98`) | `0.94` | `132.50` | `14.2` | `0.834` | `196.3` | **Full R2C (`+ AoI + StalePred`)** |
| `R1_no_risk` | `12.21 ± 2.58` (`±3.57`) | `1.31` | `100.38` | `0.0` | `N/A` | `0.0` | Full minus `Risk` |
| `R2_fixed_top1` | `13.53 ± 1.45` (`±2.01`) | `2.00` | `131.25` | `48.9` | `0.895` | `211.3` | Full minus `Adaptive-K` (`K=1`) |
| `R3_no_link_rel` | `8.59 ± 9.91` (`±13.74`) | `1.13` | `115.81` | `13.1` | `0.869` | `149.3` | Full minus `LinkReliability` |
| `R4_no_aoi_pred` | `3.63 ± 2.47` (`±3.42`) | `0.63` | `119.94` | `23.6` | `0.880` | `160.7` | Identical flags to `A5` |

### Critical Diagnosis of What the Ablations Actually Show
1. **Why the Full Model (`A6`) Trails `A2/A3/A4` at 50k (and Why `TGN-APC` Trails `Dense MAPPO` at 100k):**
   Look at the consistent pattern across **both** experiments: turning on `use_message_cache=True` (`TGN-APC`, `A5`, `A6`, `R2`, `R3`, `R4`) causes severe early-training drag (`50k` returns `3.63–13.53` vs `15.80–27.35` without cache; `100k` `TGN-APC` `14.49` vs `Dense MAPPO` `24.79`). In `AoIMessageCache` (`backend/app/communication/message_cache.py`), old `message_encoder` latents remain cached and fed into `StaleStateContextProjector` for up to 10 steps even while `message_encoder` weights are rapidly drifting during early PPO updates, creating stale-representation non-stationarity until `100k–250k` steps.
2. **Evidence That Each R2C Component Still Has Purpose:**
   - **Risk Features (`R1_no_risk` vs `A6`):** Removing risk estimator collapsed trigger probability to `0.0` msgs/ep! Risk scores are essential to prevent silent gate collapse.
   - **Adaptive Top-K + LinkRel (`A3 -> A4`):** Adding adaptive Top-K produced the lowest collisions in the entire ablation (`71.19` vs `113.56` `A2`, `-37.3%`).
   - **AoI Weighting + Stale Prediction (`A5` vs `A6`):** Adding AoI attenuation + CV prediction over raw stale caching nearly doubled return (`3.63 -> 6.37`) and orders (`0.63 -> 0.94`), reversing the pre-fix 6k failure (`A5=-4.43 > A6=-12.71`), though still immature at 50k.
   - **Duplicate Ablation Artifact:** `R4_no_aoi_pred` and `A5_plus_cache_only` share identical `R2CConfig` flags (`use_message_cache=True, use_aoi_features=False, use_stale_prediction=False`), producing duplicate `3.6315` rows.

---

## 12. Generalization Analysis (`generalization.csv`, `4` Presets × `4` Fleet Sizes `N∈{2,4,6,8}`)

Evaluated for `6` models (`IPPO`, `MAPPO`, `Dense MAPPO`, `IC3Net`, `TarMAC`, `R2C-MAPPO`, `100k` 3-seed mean × 6 eps/cell; note `TGN-APC` & `MA-DyRoLT` were not included in `gen_candidates`):

- **Overall Means (`16` cells):** `MAPPO` (`35.39` ret, `5.45` ord, `176.5` coll), `IPPO` (`34.85`, `5.29`, `156.6`), `TarMAC` (`33.83`, `5.63`, `166.9`, `600` msgs), `IC3Net` (`28.03`, `3.85`, **`113.7` coll**, `23.4` msgs), **`R2C-MAPPO` (`26.21`, `3.73`, `129.4` coll, `31.1` msgs)**, `Dense MAPPO` (`18.81`, `4.31`, `192.2` coll, `3,000` msgs).
- **High-Congestion Advantage (`bottleneck`, `N=8`):**
  `Dense MAPPO` suffers catastrophic breakdown (`-3.58` return, `430.56` collisions, `6,720` msgs). **`R2C-MAPPO` stays cleanly positive (`+17.39` return, `5.17` orders, `323.67` collisions, `57.06` msgs)**, beating `TarMAC` (`16.82` ret, `417.1` coll, `960` msgs) and `IC3Net` (`15.99` ret, `4.61` ord) in return while trailing `IPPO` (`19.53`) and `MAPPO` (`18.70`) slightly on return (`-2.14` / `-1.31`) with fewer collisions (`-16.7%` / `-22.8%`).
- **Missing Baselines in `generalization.csv`:** `TGN-APC` and `MA-DyRoLT` were excluded from `gen_candidates` in `scripts/run_research_suite.py` (line 371), and fleet sizes `N=12, 16` have not been tested (current `max_agents=8`).

---

## 13. Statistical Analysis (`research_results.json` Paired Tests at `100k`, `n=3` Seeds)

Paired two-sided t-tests (`df = 2`, tiny sample `n=3`) and Cohen's $d$:

| Comparison (`r2c_mappo - baseline`) | `ideal` Mean Diff (`p`, `d`) | `loss_20pct` (`p`, `d`) | `delay_100ms` (`p`, `d`) | `burst_ge` (`p`, `d`) | `combined_stress` (`p`, `d`) | Evidence Tier |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| vs. `ippo` | `-14.36` (`0.084`, `-1.87`) | `-14.18` (`0.079`, `-1.92`) | `-13.89` (`0.081`, `-1.90`) | `-14.17` (`0.080`, `-1.91`) | `-13.72` (`0.112`, `-1.58`) | R2C **worse** (large $d$, non-sig at $n=3$) |
| vs. `mappo` | `-10.02` (`0.231`, `-0.98`) | `-9.83` (`0.221`, `-1.01`) | `-9.55` (`0.224`, `-1.00`) | `-9.82` (`0.228`, `-0.99`) | `-9.37` (`0.279`, `-0.85`) | R2C **worse** (non-sig at $n=3$) |
| vs. `tarmac_mappo` | `-10.91` (`0.113`, `-1.57`) | `-10.05` (`0.115`, `-1.55`) | `-9.49` (`0.103`, `-1.66`) | `-9.53` (`0.095`, `-1.73`) | `-8.16` (`0.230`, `-0.98`) | R2C **worse** on return (non-sig at $n=3$) |
| vs. `ic3net_mappo` | `-0.41` (`0.945`, `-0.05`) | `-0.94` (`0.890`, `-0.09`) | `-0.68` (`0.929`, `-0.06`) | `-0.66` (`0.911`, `-0.07`) | `-0.12` (`0.987`, `-0.01`) | **Statistical tie** |
| vs. `ma_dyrolt_mappo` | `+2.32` (`0.676`, `+0.28`) | `+4.24` (`0.366`, `+0.67`) | `+2.59` (`0.630`, `+0.32`) | `+1.07` (`0.792`, `+0.17`) | `+2.61` (`0.622`, `+0.33`) | Observed improvement, non-sig |
| vs. `dense_mappo` | `+3.96` (`0.234`, `+0.97`) | `+6.80` (`0.160`, `+1.26`) | **`+7.21` (`0.005`, `+8.10`)** | `+2.05` (`0.470`, `+0.51`) | `+6.23` (`0.136`, `+1.40`) | Observed + **sig** under `delay_100ms` |
| vs. `tgn_apc_mappo` | **`+14.57` (`0.021`, `+3.94`)** | **`+16.38` (`0.020`, `+4.07`)** | **`+15.20` (`0.028`, `+3.40`)** | **`+16.11` (`0.022`, `+3.83`)** | **`+15.05` (`0.0003`, `+33.3`)** | **Statistically significant** improvement |

*Note:* With `n=3` seeds and unadjusted tests across 35 pairs, only `tgn_apc_mappo` (`p ≤ 0.028`) and `dense_mappo` under `delay_100ms` (`p = 0.005`) meet nominal `p < 0.05`; under strict Bonferroni (`α = 0.05/35 = 0.0014`), only `r2c_mappo vs tgn_apc_mappo` under `combined_stress` (`p = 0.0003`) survives.

---

## 14. Missing & Unexported Metrics Inventory

- **Implemented in `WarehouseEnv` / `ChannelMetrics` / `suite.py` but NOT exported to `comparisons.csv`:**
  `total_near_misses`, `deadlock_steps`, `min_inter_robot_dist`, `mean_order_completion_steps` (only in DB), `in_queue_messages`, `bandwidth_deferred_events`, `stale_uses`, `cache_hits`, `cache_misses`, `p95_latency_ms`, `p95_aoi_ms`.
- **Completely Unavailable in Codebase Today:**
  Median & P95 completion time, episode makespan, robot utilization %, idle time %, total distance travelled, distance per order, task allocation efficiency, workload imbalance, navigation success rate, deadlock recovery success %, inference latency (mean & P95 ms/step), runtime RAM/VRAM per-episode logs, policy failure counters in eval CSVs, explained variance in `train_history.json`, and `N=12, 16` generalization (capped at `max_agents=8`).

---

## 15. Experimental Limitations

1. **Unconverged `100k` Horizon:** All 8 algorithms still had positive learning slopes (`+11` to `+27` val return over `50k->100k`) and high critic loss (`5.0–7.7`).
2. **Asymmetric Stage 2 Budget:** Only `r2c_mappo` `seed=42` ran to `250k`; none of `s101/s202` or the 7 baselines did.
3. **Underpowered Sample Size (`n=3` seeds):** High inter-seed variance (especially `IC3Net ±8.19`, `MA-DyRoLT ±10.72`, `R2C ±3.42`) prevents statistical significance on most pairwise contrasts.
4. **Resumability Gap:** `latest.pt` lacks RNG & LR-scheduler state (`sched=False, rng=False`).
5. **Local-Obs Self-Sufficiency on `medium`:** Because local `47`-dim observations already convey peer proximity (top-2 + LiDAR) and A\* waypoints, `IPPO`/`MAPPO` perform strongly without communication, muting the task-reward necessity of messaging outside extreme congestion (`bottleneck N=8`).
6. **Ablation Sample/Horizon Limit:** `50k` ablation is too short for `GRU + Cache + AoI` (`A5/A6`) to mature, and `A5` duplicates `R4`.

---

## 16. R2C-MAPPO Strengths (Supported by Evidence)

1. **98.8% Communication Reduction Without Congestion Loss:** Uses `17.5` msgs/ep vs `Dense MAPPO` (`1,440`) and `TarMAC` (`478.6`), sustaining **`PDR = 1.000`** with `0` queue drops under `bw_limited_256B` (where `Dense` and `TGN-APC` collapse to `PDR = 0.250` and `TarMAC` to `0.750`).
2. **24–39% Collision Reduction vs. Dense/Un-gated Baselines:** `72.40` collisions vs `86.46` (`IPPO`), `95.11` (`TarMAC`), `105.75` (`MAPPO`), `118.35` (`Dense`).
3. **Congestion Scalability (`bottleneck N=8`):** Positive `+17.39` return (`5.17` ord) where `Dense MAPPO` crashes to `-3.58`.
4. **Tight Multi-Seed Stability (`val_ret` std `±3.42`):** Much more consistent across seeds than `IC3Net` (`±8.19`) or `MA-DyRoLT` (`±10.72`).
5. **Clear Extended-Budget Scaling (`250k s42`):** Return climbs to `39.48–40.30` (`4.38–4.75` orders at `N=4`; `7.13` at `N=8` beating `Heuristic-A*`'s `7.00`).

---

## 17. R2C-MAPPO Weaknesses (Evident in Existing Data)

1. **Trails `IPPO`, `TarMAC`, and `MAPPO` by `9.8–14.1` Return and `1.8–2.1` Orders at `100k`:** Coupled GRU/risk/trigger/router/cache architecture converges much more slowly than single-head MLP baselines.
2. **No Clear 100k Advantage Over `IC3Net-Style MAPPO`:** `IC3Net` slightly edges `R2C-MAPPO` on `100k` mean return (`30.33` vs `29.59`) and orders (`3.35` vs `3.28`) with fewer parameters (`1.15 MB` vs `1.22 MB`).
3. **Cache/AoI Drag at `50k–100k` (`A5=3.63`, `A6=6.37`, `TGN-APC=14.49`):** Enabling `use_message_cache=True` degrades `50k` and `100k` return significantly compared to cache-off triggers (`A2=27.35`, `IC3Net=30.33`).
4. **Elevated `mean_aoi_ms` (`205.8 ms`):** Rare transmissions + long `cache_max_age=10` produce stale cached packets `4×–6×` older than uncached peers.
5. **Absolute Safety Still Weak vs. Classical Planner:** `72.4` collisions/ep vs `2.38` for `Heuristic-A*`.

---

## 18. Does R2C-MAPPO Currently Demonstrate Improvement?

**Mixed / Conditional — Yes on communication efficiency & collision reduction vs. dense/no-comm baselines; NO on overall task return & order throughput vs. `IPPO`, `MAPPO`, `TarMAC`, and `IC3Net` at the matched `100k` budget.**

Claiming blanket superiority of `R2C-MAPPO` over all 7 baselines from the existing `100k` (`+` single-seed `250k`) evidence is **not scientifically defensible**.

---

## 19. Which Improvements Are Supported vs. Unsupported Today

- **Supported by Matched `100k` Evidence:**
  - Large bandwidth savings (`-98.8%` vs `Dense`, `-96.3%` vs `TarMAC`) and zero `256B` queue overflow (`PDR=1.000` vs `0.250`/`0.750`).
  - Lower collision exposure than `IPPO`, `MAPPO`, `TarMAC`, and `Dense MAPPO`.
  - Statistically significant return gains over `TGN-APC-MAPPO` (all 5 tested scenarios) and `Dense MAPPO` (under `delay_100ms`), and breakdown resistance at `bottleneck N=8`.
- **NOT Supported Yet by Matched Evidence:**
  - Superiority in task return or order completion rate over `IPPO`, `MAPPO`, `TarMAC-MAPPO`, or `IC3Net-MAPPO` at equal training budgets.
  - Causal proof that `GRU + Top-K + Cache/AoI` outperforms `IC3Net`-style `GRU + Trigger` when trained to equal asymptotic budgets.

---

## 20. Experiments Required for Stronger Conclusions

1. **Matched `500k` Multi-Seed Training (`8 × 3 × 500k`):** Required to establish where all 8 algorithms actually plateau (`250k` R2C `s42` jumped `+4.7–6.0`, so `500k` tests whether R2C catches/surpasses `IPPO`/`MAPPO`/`TarMAC`/`IC3Net` asymptotically under equal compute).
2. **Complete All Baselines in Generalization (`TGN-APC`, `MA-DyRoLT`) & Export Missing Metrics (`near_misses`, `deadlock_steps`, `min_dist`, `p95_aoi`, `p95_latency`, `inference_latency_ms`).** *(Only after Phase 0 approval!)*
3. **Budget-Matched Extended Ablation (`100k–250k` or `500k` for `A2`, `A4`, `A5`, `A6`):** Crucial to isolate whether the `A6` cache/AoI drag disappears once converged or genuinely hurts compared to `A2`/`A4`.
4. **Low-Observability / Coordination-Critical Scenario Test:** Adding partial-FOV / `sensor_range` or multi-agent corridor tests if needed later (post-review, only if approved) so communication genuinely resolves partial observability beyond `IPPO`.
