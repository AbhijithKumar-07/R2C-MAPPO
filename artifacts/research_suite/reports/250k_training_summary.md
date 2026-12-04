# Stage A (250k) Training Summary & Matched Multi-Seed Analytics

> **Historical `v2` Snapshot (`R2C-MAPPO v2` vs Baselines at `250K`):** This report captures the exact Stage A diagnosis where unmodified **`R2C-MAPPO v2`** ranked `#7` of `8` at `250K`. Those root causes (Section 3, item 4) directly motivated the **`R2C-MAPPO v3 / v3.1 / v3.2 Sparse`** architecture fixes, after which **`R2C-MAPPO v3.1`** climbed to **`#1` at `250K` (`50.06 ± 2.07`)** and **`#1` across all 12 scenarios & 16 generalization cells at `500K` (`53.51` mean return, `10.7` msgs/ep)**. See [r2c_mappo_full_architecture_audit_and_improvement.md](r2c_mappo_full_architecture_audit_and_improvement.md), [PROGRESS_LOG.md](../v3_ablations/PROGRESS_LOG.md), and [README.md](../../../README.md).

**Stage Completed:** `24 / 24` runs (`8` algorithms × `3` seeds: `42, 101, 202`) at exact `250,368` environment steps per seed  
**Hardware:** `NVIDIA GeForce RTX 3070 Ti Laptop GPU` / `12th Gen Intel i7-12650H` / `15.71 GB RAM` (CPU vectorized rollouts, `num_envs=12`, identical hyperparameters across all 8 policies)  
**Channel & Environment Configuration:** `medium` procedural warehouse, `fleet_counts=[2, 4, 6]`, `max_steps=120`, `gilbert_elliott` (`delay_ms=[0, 50]`, `bandwidth=1024 B/step`)

---

## 1. Per-Algorithm Progression (`100k` → `250k`, 3 Matched Seeds)

All metrics below are computed directly from saved `artifacts/research_suite/runs_250k/<alg>/seed_<seed>/train_history.json` compared against the `100k` archive (`artifacts/research_suite/runs/`):

| Rank (250k Val) | Algorithm | 100k Best Val Ret | 250k Best Val Ret (Mean ± SD) | Δ (100k → 250k) | 250k Last Val Ret | Orders (100k → 250k) | Tail-5 Collisions | Tail-5 Attempted Msgs | Tail-5 PDR | Tail-5 AoI (ms) | Tail-5 Critic EV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **IPPO** | 40.64 | **46.75 ± 0.85** | +6.11 | 44.52 ± 1.18 | 3.83 → **4.50** | 82.5 | 0.0 | N/A | 0.0 | 0.446 |
| **#2** | **MAPPO (No Comm)** | 37.16 | **44.99 ± 4.23** | +7.83 | 42.66 ± 2.49 | 3.78 → **4.39** | 103.2 | 0.0 | N/A | 0.0 | **0.622** |
| **#3** | **TarMAC-MAPPO** | 38.33 | **44.18 ± 1.51** | +5.85 | 41.05 ± 1.41 | 3.89 → **4.33** | 113.3 | 487.2 | 0.889 | **71.5** | 0.570 |
| **#4** | **Dense MAPPO** | 23.38 | **39.33 ± 1.93** | **+15.95** | 35.37 ± 0.77 | 3.11 → **4.28** | 99.9 | 1796.0 | 0.726 | 89.6 | 0.559 |
| **#5** | **IC3Net-MAPPO** | 26.21 | **38.14 ± 2.54** | +11.93 | 35.57 ± 4.84 | 2.22 → **3.61** | 70.1 | 394.0 | 0.890 | 74.4 | 0.557 |
| **#6** | **MA-DyRoLT-MAPPO** | 28.04 | **37.04 ± 3.89** | +9.00 | 31.93 ± 10.63 | 2.33 → **3.33** | **68.6** | 222.4 | **0.891** | 73.3 | 0.493 |
| **#7** | **R2C-MAPPO (Ours)** | 29.21 | **33.90 ± 3.49** | +4.69 | 28.29 ± 4.58 | 2.89 → **3.17** | 80.3 | **146.4** | 0.882 | 242.3 | 0.436 |
| **#8** | **TGN-APC-MAPPO** | 18.44 | **25.44 ± 7.22** | +6.99 | 19.19 ± 9.48 | 2.00 → **2.83** | 77.4 | 1796.0 | 0.726 | 113.4 | 0.409 |

### Individual Seed Breakdown (`250k` Best Validation Return & Step)

- **IPPO:** `s42=47.57` (@196k), `s101=45.87` (@250k), `s202=46.82` (@245k)
- **MAPPO:** `s42=40.22` (@245k), `s101=48.26` (@245k), `s202=46.50` (@221k)
- **TarMAC-MAPPO:** `s42=42.57` (@172k), `s101=44.40` (@196k), `s202=45.57` (@196k)
- **Dense MAPPO:** `s42=41.02` (@245k), `s101=37.23` (@172k), `s202=39.73` (@245k)
- **IC3Net-MAPPO:** `s42=38.52` (@196k), `s101=40.47` (@250k), `s202=35.44` (@250k)
- **MA-DyRoLT-MAPPO:** `s42=39.49` (@221k), `s101=32.56` (@172k), `s202=39.06` (@250k)
- **R2C-MAPPO:** `s42=36.25` (@184k), `s101=35.56` (@221k), `s202=29.90` (@196k)
- **TGN-APC-MAPPO:** `s42=32.35` (@147k), `s101=26.01` (@250k), `s202=17.94` (@122k)

---

## 2. Paired Comparisons (`R2C-MAPPO` vs. Baselines at `250k` Best Val Return, `n=3` Seeds)

| Comparison | Mean Diff (`R2C - Base`) | Per-Seed Diffs `[42, 101, 202]` | Paired `t` | Two-Sided `p` |
| :--- | :---: | :---: | :---: | :---: |
| R2C vs IPPO | **-12.85** | `[-11.31, -10.31, -16.93]` | -6.238 | 0.0247 |
| R2C vs MAPPO (No Comm) | **-11.09** | `[-3.97, -12.70, -16.60]` | -2.968 | 0.0972 |
| R2C vs TarMAC-MAPPO | **-10.28** | `[-6.32, -8.84, -15.67]` | -3.677 | 0.0666 |
| R2C vs Dense MAPPO | **-5.43** | `[-4.77, -1.67, -9.84]` | -2.279 | 0.1503 |
| R2C vs IC3Net-MAPPO | **-4.24** | `[-2.26, -4.91, -5.54]` | -4.219 | 0.0519 |
| R2C vs MA-DyRoLT-MAPPO | **-3.13** | `[-3.23, +3.01, -9.17]` | -0.891 | 0.4670 |
| R2C vs TGN-APC-MAPPO | **+8.47** | `[+3.90, +9.55, +11.95]` | +3.549 | 0.0711 |

---

## 3. Honest Research Verdict at `250k` (Before Held-Out `250k` Evaluation Finishes)

1. **All 8 models improved materially from `100k` to `250k`**, proving `100k` was heavily undertrained — especially for dense/gated architectures (`Dense MAPPO` +15.95, `IC3Net-MAPPO` +11.93, `MA-DyRoLT-MAPPO` +9.00).
2. **Does `R2C-MAPPO` improve validation task performance over the 7 baselines at `250k`? NO — not on return or completed orders.**
   - At matched `250k` steps, `R2C-MAPPO` ranks **#7 of 8** in validation return (`33.90 ± 3.49`) and validation orders (`3.17`), only outperforming `TGN-APC-MAPPO` (`25.44 ± 7.22`).
   - Its `100k → 250k` improvement (`+4.69`) is the smallest among all 8 algorithms.
3. **Where `R2C-MAPPO` DOES show measurable advantage:**
   - **Communication bandwidth & channel efficiency:** `146.4` attempted messages per episode (`~12.3×` fewer than Dense MAPPO / TGN-APC at `1,796.0`, `~3.3×` fewer than TarMAC at `487.2`, and `~1.5×` fewer than MA-DyRoLT at `222.4`) while maintaining `PDR = 0.882` (avoiding the queue-saturation collapse seen in Dense/TGN-APC at `PDR = 0.726`).
   - **Moderate collision reduction vs un-gated / dense policies:** `80.3` tail collisions vs TarMAC (`113.3`), MAPPO (`103.2`), Dense MAPPO (`99.9`), and IPPO (`82.5`), though still behind `MA-DyRoLT-MAPPO` (`68.6`) and `IC3Net-MAPPO` (`70.1`).
4. **Why are the two `use_message_cache=True` policies (`R2C-MAPPO` #7, `TGN-APC-MAPPO` #8) trailing on validation return?**
   - **Elevated AoI exposure (`242.3 ms` vs `71.5–89.6 ms`) + lower critic explained variance (`0.436`) + slow comm-gate/estimator co-adaptation:** Retaining cached stale representations up to `10` steps with low message rates increases mean AoI to `242.3 ms`, and joint optimization of the stale-state estimator alongside non-stationary PPO actors learns slower than simple no-comm (`IPPO`/`MAPPO`) or clean attention (`TarMAC`) policies.
5. **Pending Next Verification:** Held-out `250k` evaluation across all 11 robustness scenarios (`ideal` → `bw_limited_256B` → `combined_stress`) and layout/fleet generalization is currently running in `artifacts/research_suite/evaluation_250k/`, while Stage B (`500k` extension across all 24 runs) is actively training (`runs_500k/`).
