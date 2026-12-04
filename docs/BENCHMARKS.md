# Multi-Agent Warehouse & Communication Benchmark Suite (`BENCHMARKS.md`)

**Umbrella Repository:** `CommMAPPO` · **Branch:** `main`  
**Primary Benchmark Environment:** Headless Procedural Dynamic Warehouse (`backend/app/envs/warehouse_env.py`)

---

## 1. Procedural Dynamic Warehouse Benchmark (`WarehouseEnv`)

All experiments reported at `50K`, `100K`, `250K`, and `500K` steps evaluate algorithms inside our continuous 2D multi-AMR warehouse simulator (`dt = 0.05 s`, `max_steps = 120`, `obs_dim = 47`, continuous velocity actions `[-1, 1]^2`):

- **Four Topological Layout Presets (`ProceduralLayoutGenerator`):**
  1. `small` — compact dense aisle grid (`max_agents=8`).
  2. `medium` — primary training and multi-scenario benchmark preset (`active_robot_counts=[2, 4, 6]` during training; `N=4` held-out channel stress suite).
  3. `large` — long-horizon sparse-reward navigation across extended aisles.
  4. `bottleneck` — narrow shared corridor stressing deadlock resolution, collision avoidance, and selective risk-triggered coordination (`bottleneck_N8` is our hardest unseen generalization cell).
- **Dynamic Operational Disturbances:**
  - Stochastic pickup/delivery order arrivals (`order_arrival_prob=0.08`) with priority and due windows, multi-step load/unload timers, dynamic forklifts along derived A\* aisles (`num_forklifts=2`), scheduled aisle closures, and `8`-ray geometric LiDAR against walls/racks/peers.
- **Strict Train / Validation / Test Seed Separation (`layout_generator.py`):**
  - `TRAIN_LAYOUT_SEEDS`: `1000..2999`
  - `VAL_LAYOUT_SEEDS`: `5000..5499` (validation checkpointing only)
  - `TEST_LAYOUT_SEEDS`: `6000..6499` (held-out evaluation only)

---

## 2. `12`-Scenario Network & Channel Stress Suite

Evaluated per trained seed across `8` held-out episodes (`3` seeds × `8` eps = `24` rollouts/scenario) in [evaluate_500k_complete.py](../scripts/evaluate_500k_complete.py) and [suite.py](../backend/app/evaluation/suite.py):

1. `default_ge`: Training Gilbert-Elliott regime (`p_GB=0.05, p_BG=0.30, drop_G=0.02, drop_B=0.60, delay={0,50}ms, bw=1024 B/step`).
2. `ideal`: Lossless, zero-delay, unconstrained channel.
3. `loss_5pct`, `loss_10pct`, `loss_20pct`, `loss_30pct`: Independent Bernoulli packet-loss sweep.
4. `delay_50ms`, `delay_100ms`, `delay_200ms`: Multi-step transmission latency sweep (`1`, `2`, `4` steps at `50 ms/step`).
5. `burst_ge`: Severe Markov burst outage (`p_GB=0.08, p_BG=0.25, drop_G=0.02, drop_B=0.70`).
6. `bw_limited_256B`: Tight per-step byte ceiling (`256 B/step`, `queue_capacity_packets=16`) — exposes broadcast congestion collapse (`Dense` / `TGN-APC` drop to `0.250` PDR vs **`0.997` PDR** for `R2C-MAPPO v3.1`).
7. `combined_stress`: Simultaneous `15%` packet drop, `50/100 ms` delay, `512 B/step` bandwidth limit, and `1.2` range cap (`R2C-MAPPO v3.1` sustains **`0.878` PDR** and **`52.26` return** using `5.5` msgs/ep).

---

## 3. `16`-Cell Cross-Layout & Fleet-Size Generalization Grid

All trained policies are tested zero-shot without retraining across all `4 × 4 = 16` `(layout, fleet size)` combinations (`small`, `medium`, `large`, `bottleneck` × `N in {2, 4, 6, 8}`, `6` held-out episodes × `3` seeds = `18` episodes/cell). This tests whether policies trained on `medium` (`N in {2,4,6}`) generalize to unseen `large`/`bottleneck` topologies and unseen `N=8` congestion.

---

## 4. Legacy Prototype Reference

Earlier exploratory discrete-world utilities (`backend/app/envs/cooperative_world.py`, `backend/app/envs/wrappers.py` PettingZoo `ParallelEnv` adapter, and `datasets/{starcraft2,traffic,vanet}/`) remain in the repository for historical reference. All `50K`, `100K`, `250K`, and `500K` research benchmarks reported in `README.md`, `evaluation_250k/`, and `evaluation_500k_v3/` use the continuous `WarehouseEnv` and `StochasticChannelSimulator` suite above.
