# Empirical Benchmark Results for Research Paper

**Research Proposal:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments  
**Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu  
**Benchmark Environment:** Procedural Dynamic Warehouse (`medium` `N=4`, `max_steps=120`, `obs_dim=47`) & `16`-Cell Cross-Topology/Fleet Grid  
**Seeds Evaluated:** `[42, 101, 202]` (`500,736` steps/seed; `8` held-out test eps/seed × `3` seeds = `24` eps/scenario; `6` × `3` = `18` eps/generalization cell)

*(All numbers below come directly from [comparisons_500k_final.csv](../artifacts/research_suite/evaluation_500k_v3/comparisons_500k_final.csv), [generalization_500k_final.csv](../artifacts/research_suite/evaluation_500k_v3/generalization_500k_final.csv), [comparisons_250k.csv](../artifacts/research_suite/evaluation_250k/comparisons_250k.csv), and [v3_ablations/](../artifacts/research_suite/v3_ablations/).)*

---

## Table 8. Complete `500K` Multi-Algorithm Comparison (Mean Across `12` Channel Regimes, `final.pt`)

| Model | Category | Mean Return ↑ | `default_ge` Return (± CI95) ↑ | Orders / Ep ↑ | Collisions ↓ | Messages / Ep ↓ | Mean AoI (ms) ↓ | Mean PDR ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heuristic-A\*** | Classical planner | `43.68` | `43.68` | `4.62` | `2.4` | `0.0` | `0.0` | `N/A` |
| **IPPO** | Independent RL (`No Comm`) | `52.53` | `52.53 ± 1.71` | `6.12` | **`50.0`** | `0.0` | `0.0` | `N/A` |
| **MAPPO (No Comm)** | CTDE MARL (`No Comm`) | `48.92` | `48.92 ± 1.52` | `6.21` | `94.3` | `0.0` | `0.0` | `N/A` |
| **Dense MAPPO** | Broadcast All-to-All | `44.49` | `44.55 ± 1.92` | `6.29` | `77.0` | `1440.0` | `112.6` | `0.766` |
| **IC3Net-Style MAPPO** | Learned Gated Broadcast | `39.46` | `39.92 ± 4.56` | `4.75` | `68.7` | `131.7` | `82.4` | `0.878` |
| **TarMAC-Style MAPPO** | Targeted Attention (Top-1) | `49.10` | `48.39 ± 6.73` | `6.26` | `69.2` | `478.7` | `103.5` | `0.878` |
| **TGN-APC-Style MAPPO** | Temporal Graph + AoI Cache | `26.54` | `28.84 ± 10.01` | `3.74` | `54.0` | `1440.0` | `126.7` | `0.766` |
| **MA-DyRoLT-Style MAPPO** | Risk + GRU + Top-2 Routing | `37.40` | `37.55 ± 5.33` | `4.45` | `62.6` | `167.6` | `89.6` | `0.896` |
| **R2C-MAPPO v3.2 Sparse (Ours)** | Calibrated Risk-Prior CTDE | `51.97` | `53.73 ± 4.98` | **`6.41`** | `67.8` | `44.0` | `129.7` | `0.905` |
| **R2C-MAPPO v3.1 (Ours, `th=0.65`)** | **Reliability & Risk-Aware CTDE** | **`53.51`** | **`53.94 ± 0.60`** | `6.37` | `54.7` | **`10.7`** | **`82.8`** | **`0.932`** |

*(At `250K`, original `R2C-MAPPO v2` scored `33.09–34.81` return, `3.71–4.04` orders, `40.8–59.7` msgs/ep, `200–233 ms` AoI in `comparisons_250k.csv`.)*

---

## Table 9. Component-Level Architectural Progression (`50K` Stage 1 to `500K`)

| Variant | Cache / Freshness / Kinematics | Critic / LR / Trigger Calibration | `50K` Val Best | `50K DET` Return | `250K DET` Return (Msgs) | `500K DET` Return (Msgs) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`E0_orig_r2c_v2`** | `latent`, norm `w_norm`, `0D` kin | `fixed`, `constant`, `NoVClip` | `6.29` | `2.45 ± 2.07` | `34.21–34.81` (`40.8–46.8`) | — |
| **`E1_no_cache`** | `use_message_cache=False` | `MLP`, `constant`, `NoVClip` | `14.74` | `15.57 ± 2.41` | — | — |
| **`E3_raw_reencode_cache`** | `raw_reencode` + `unnorm_fg` + `8D` kin | `MLP`, `constant`, `NoVClip` | `13.13` | `13.36 ± 4.77` | — | — |
| **`E7b_gru_stability` (`v3`)** | `E3` (`raw_reencode`, `alpha=0.35, max_age=5`) | `GRU`, `fixed ±0.2`, `cosine` | **`21.60`** | **`18.85 ± 1.43`** | `38.66 ± 8.38` (`119.1`) | — |
| **`E10f_v31` (`v3.1`)** | `E3` + `GRU` | `std_scaled` vclip, `cosine`, `th=0.65` | `14.37` *(t=0.30)* | `19.50 ± 5.50` | `48.52` (`23.4`, `th=0.60`) | **`53.94 ± 0.60` (`11.4`)** |
| **`E10g_v32_sparse` (`v3.2`)** | `E3` + `GRU` + `smooth_urg` | `std_scaled`, `cosine`, `prior(2.2, 0.55)` | — | — | `48.78 ± 2.76` (**`14.0`**) | `53.73 ± 4.98` (`47.3`, `th=0.60`) |

---

## Table 10. Robustness Across Channel Perturbations at `500K` (`R2C-MAPPO v3.1`, `th=0.65`)

| Scenario | Return (± CI95) ↑ | Orders ↑ | Collisions ↓ | Msgs / Ep ↓ | AoI (ms) ↓ | PDR ↑ | `Dense MAPPO` Return / PDR | `TarMAC` Return / PDR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ideal`** (`0%` loss) | `52.90 ± 2.19` | `6.29` | `54.6` | `10.9` | `70.0` | `1.000` | `43.14` / `1.000` | `48.77` / `1.000` |
| **`default_ge`** | `53.94 ± 0.60` | `6.38` | `53.7` | `11.4` | `78.0` | `0.948` | `44.55` / `0.902` | `48.39` / `0.902` |
| **`loss_10pct`** | `53.94 ± 1.34` | `6.46` | `54.9` | `11.0` | `69.8` | `0.930` | `44.99` / `0.904` | `50.08` / `0.904` |
| **`loss_30pct`** | **`54.22 ± 2.60`** | **`6.58`** | `54.7` | `11.8` | `72.1` | `0.796` | `42.85` / `0.707` | `49.04` / `0.706` |
| **`delay_200ms`** | `53.64 ± 0.81` | `6.42` | `54.7` | `10.5` | **`135.4`** | `1.000` | `44.62` / `0.519` | `48.24` / `0.967` |
| **`burst_ge`** | `53.54 ± 2.30` | `6.33` | `53.3` | `12.6` | `70.9` | `0.818` | `45.34` / `0.823` | `51.29` / `0.827` |
| **`bw_limited_256B`** | `53.17 ± 1.50` | `6.33` | `56.2` | `11.0` | **`74.1`** | **`0.997`** | `44.32` / `0.250` | `49.96` / `0.750` |
| **`combined_stress`** | `52.26 ± 1.62` | `6.12` | `55.8` | **`5.5`** | **`95.3`** | **`0.878`** | `45.15` / `0.464` | `49.13` / `0.749` |

---

## Table 11. Unseen Fleet & Topology Scalability (`500K`, `bottleneck` Layout)

| Fleet Size ($N$) | `Dense MAPPO` Ret / Coll / Msgs | `TarMAC` Ret / Coll / Msgs | `IPPO` (`No Comm`) Ret / Coll | `MAPPO` (`No Comm`) Ret / Coll | **`R2C-MAPPO v3.1` (`th=0.65`) Ret / Ord / Coll / Msgs** | Msg Reduction vs `Dense` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$N = 2$** | `51.08` / `46.2` / `240.0` | `52.97` / `41.1` / `240.0` | **`55.54`** / `26.9` | `52.08` / `49.4` | `55.15` / **`3.11`** / `31.2` / **`1.39`** | **`99.4%`** |
| **$N = 4$** | `36.55` / `115.1` / `1440.0` | `37.86` / `123.1` / `480.0` | `47.01` / `83.6` | `42.56` / `128.3` | **`48.33`** / **`5.89`** / `83.9` / **`9.11`** | **`99.4%`** |
| **$N = 6$** | `22.96` / `226.9` / `3600.0` | `34.46` / `202.1` / `720.0` | `39.76` / `165.4` | `32.83` / `259.3` | **`42.58`** / **`7.89`** / **`142.8`** / **`15.11`** | **`99.6%`** |
| **$N = 8$** | `12.36` / `361.4` / `6720.0` | `29.42` / `316.7` / `960.0` | `34.27` / `257.8` | `29.81` / `357.6` | **`40.05`** / **`10.50`** / **`222.6`** / **`25.56`** | **`99.6%`** |
