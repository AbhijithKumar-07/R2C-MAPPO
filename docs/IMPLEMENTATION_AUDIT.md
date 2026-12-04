# CommMAPPO Repository Audit (`IMPLEMENTATION_AUDIT.md`)

**Audit Date:** 2026-12-03  
**Target Specification:** `CommMAPPO_R2C_MAPPO_Master_Research_and_Implementation_Blueprint.docx` (v2.0)  
**Umbrella Repository:** `CommMAPPO`  
**Proposed Algorithm:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient MAPPO*)

> **Historical Initial-Audit Snapshot (Resolved in Phases 1–13):** Every critical gap identified below (discrete-only placeholder physics, broken `Comm-MAPPO` gradient flow, receiver state leak, missing Gilbert-Elliott channel / AoI cache / stale-state estimator, heuristic-only `SimulationManager`, and untrained benchmarks) was subsequently implemented and resolved. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and [README.md](../README.md) for current verification (`79` passing `pytest` tests and `500K` multi-seed benchmarks).

---

## 1. Executive Summary & Verification Snapshot

### Live Verification Results in Current Environment
All baseline checks at initial audit time were executed directly at the repository root:
- **Backend tests (`.\.venv\Scripts\python.exe -m pytest backend/tests -v`):** **44 passed, 1 warning in 13.24s** (`Python 3.12.10`, `pytest 9.2.0`).
- **Frontend TypeScript check (`npx tsc --noEmit`):** **0 errors** (exit code 0).
- **Frontend production build (`npm run build`):** **Compiled successfully** (Next.js `15.5.29`, 11/11 static pages generated).
- **README count discrepancy resolved:** `README.md` line 40 (`backend/tests/` tree comment) still states `42 unit & integration tests` (stale from before the 2 LiDAR tests were added to `backend/tests/test_environment.py`), whereas `README.md` line 68 states `44 of 44 automated tests passing` — matching the 44 collected test functions across the 6 test files (`test_algorithms.py`: 6, `test_api.py`: 7, `test_communication.py`: 8, `test_environment.py`: 12, `test_proposed_algorithms.py`: 7, `test_setup.py`: 4).

---

## 2. Dependency & Toolchain Snapshot (Verified from Runtime)

| Component | Verified Version | Source |
| :--- | :--- | :--- |
| Python | `3.12.10` (`.venv`) | `python --version` |
| PyTorch | `2.15.0+cpu` (`cuda: False`) | Runtime `.venv` |
| Gymnasium | `1.4.0` | Runtime `.venv` |
| PettingZoo | `1.27.0` | Runtime `.venv` |
| FastAPI / SQLAlchemy | `0.162.3` / `2.1.8` | Runtime `.venv` |
| NumPy | `2.5.4` | Runtime `.venv` |
| Node.js / npm | `v24.13.1` / `11.8.0` | `node --version`, `npm --version` |
| Next.js / React | `15.5.29` (`^15.2.0`) / `^19.0.0` | `next build` / `frontend/package.json` |
| TypeScript | `^5.7.3` | `frontend/package.json` |

---

## 3. Feature & Component Audit Matrix

| Component | Audit Status | Exact File(s) | Findings & Code Evidence |
| :--- | :--- | :--- | :--- |
| **2D Physics & 8-Ray LiDAR** | **Implemented & Tested** | `backend/app/envs/cooperative_world.py`, `backend/tests/test_environment.py` | Continuous velocity smoothing (`0.70*v + 0.30*target_v`), wall bounds clamping, circle–circle agent/obstacle collision detection, nearest-obstacle `(dx, dy, vx, vy)` observation, and 8-ray $360^\circ$ geometric LiDAR raycasting (`compute_lidar`). |
| **Action Space** | **Partial / Misaligned** | `backend/app/envs/cooperative_world.py`, `backend/app/envs/wrappers.py` | `WorldConfig.continuous_actions` defaults to `False` (`Discrete(5)`), while `simulation_manager.py` passes continuous 2D `[ax, ay]` vectors. PPO actors (`ActorNetwork`, `CommunicationActor`) only use `Categorical` discrete logits, not continuous Gaussian/Beta policies. |
| **Warehouse Layout & Navigation** | **Hard-Coded / Placeholder** | `backend/app/envs/cooperative_world.py`, `backend/app/core/simulation_manager.py`, `backend/app/envs/wrappers.py` | `bay_locations` are 8 hard-coded points; `simulation_manager.py` hard-codes `crossways = [0.00, -0.45, 0.45]` and `forklift1/2` paths; `wrappers.py:get_render_frame()` hard-codes `forklift_01`, `pallet_stack_01`, `dropped_box_01/02`, and `hazard_cone_01` coordinates independently of `world.obstacles`. No procedural generator, no connectivity validator, no navigation graph. |
| **Live Simulation Action Driver** | **Heuristic Only (No Neural Inference)** | `backend/app/core/simulation_manager.py` | `_compute_intelligent_actions()` drives all agents using deterministic corridor waypoints + potential-field repulsion + hardcoded distance/dot-product communication checks (`prob = 0.92` or `0.08`). It never loads `.pt` checkpoints or runs PyTorch actors. |
| **Headless Env Boundary** | **Coupled / Impure** | `backend/app/envs/wrappers.py`, `backend/app/core/training_manager.py` | `CooperativeWorldParallelEnv` contains UI-specific `get_render_frame()` with hardcoded canvas coordinates and fake battery formula (`100 - step*0.004 - idx*4`). `TrainingManager` runs inside FastAPI asyncio event loop (`ws_manager.broadcast_json`) rather than a standalone CLI trainer. |
| **MAPPO & IPPO Baselines** | **Implemented (Discrete Only, Single-Episode Bug)** | `backend/app/rl/algorithms/mappo.py`, `ippo.py`, `backend/app/rl/common/buffer.py` | `MAPPO` (CTDE critic + shared/unshared discrete `ActorNetwork`) and `IPPO` work for discrete actions, but `MAPPO` non-shared branch in `train_step()` hard-codes `self.actors[0].evaluate_actions(...)` (line 141 bug). Both assume fixed `num_agents` without active-agent masks. |
| **Comm-MAPPO Training Wiring** | **Broken Gradients & Leaks** | `backend/app/rl/algorithms/comm_mappo.py`, `backend/app/rl/communication/message_router.py` | **Critical bugs:** (1) In `train_step()` line 341, `incoming_msgs = torch.zeros_like(messages)` zeroes out routed messages during PPO updates, severing gradients to `message_encoder` and `router`. (2) Line 323 zeroes out `delta_obs` and re-samples `gate` instead of evaluating stored `old_gate_decisions` / `old_gate_log_probs` from the buffer. (3) `SelectiveMessageRouter` line 72 uses `features` of *all* receivers at step $t$ (`query_proj(features)`), leaking global future state during decentralized execution. (4) `select_actions` line 277 populates `comm_decisions["recipients"]` only if `delivered=True`, coupling sender cost to exogenous packet drops. |
| **Communication Channel** | **Placeholder** | `backend/app/rl/communication/message_router.py` | Only models `np.random.random() < self.packet_drop_rate` inside `router.forward()`. Absent: directed link states, Gilbert-Elliott burst outages, latency queues, finite bandwidth/byte caps, sequence numbers, expiration, and separate attempted vs. delivered/dropped/expired accounting. |
| **AoI Cache & Stale-State Estimation** | **Absent** | — | No per-neighbor message cache, generation timestamps, Age of Information ($\Delta_{ij}$), constant-velocity/learned stale-state prediction, or uncertainty covariance propagation ($\Sigma_{ij}$). |
| **R2C-MAPPO 5 Components** | **Absent** | — | Missing GRU temporal context encoder, local TTC/conflict interaction-risk estimator, risk/info-conditioned Bernoulli trigger with cooldown, reliability-aware adaptive Top-$K$ ($K \in \{0..K_{\max}\}$), unreliable channel integration, and AoI/stale-state estimator. |
| **Training & Benchmark Pipeline** | **Partially Broken / Unvalidated** | `backend/app/core/training_manager.py`, `backend/app/rl/benchmarks/benchmark_evaluator.py` | `training_manager.py` line 238 passes `next_val = zeros` on truncation instead of bootstrapping `V(s_terminal)` and logs fabricated `success_rate = 85.0 if mean_reward > 0 else 40.0` (line 306). `benchmark_evaluator.py` runs **untrained** random-init networks for `comm_mappo`/`mappo`/`ippo`/`qmix` and uniform random movement for `commnet`/`ic3net`/`tarmac`. |
| **Database & REST API** | **Implemented (Needs R2C Schema)** | `backend/app/db/models.py`, `backend/app/api/*.py` | SQLAlchemy models (`Experiment`, `TrainingMetric`, `EvaluationResult`, `ModelCheckpoint`) and CRUD/WS endpoints exist, but lack checkpoint loading endpoint for simulation, evaluation job runner, layout seeds, and R2C/channel/AoI metric columns. |
| **Frontend Digital Twin & UI** | **Implemented (Fixed Layout & Static Table)** | `frontend/app/*`, `frontend/components/warehouse/*` | Next.js 15 studio works with live WS telemetry, but `WarehouseRenderer.ts` draws fixed perimeter racks/highways, and `analytics/page.tsx` embeds a hardcoded static `BENCHMARK_DATA` array instead of persisted experiment comparisons. |

---

## 4. Architectural Assumptions Requiring Correction

1. **Fixed `y = 0, ±0.45` warehouse assumption:** Must be replaced with procedural layout generation, automated connectivity validation, and graph-based routing.
2. **Discrete `Discrete(5)` vs. Continuous Control:** Blueprint specifies continuous warehouse control across PPO/MAPPO/R2C-MAPPO and keeping QMIX separated if discrete-only.
3. **Decentralized Execution Contract Leak:** `SelectiveMessageRouter` currently queries receiver features `features[j]` at step $t$ before transmission. Routing must score recipients using only sender-side locally observable/cached/ACK-derived information.
4. **Channel vs. Policy Attribution:** Exogenous packet drops/delays are environment transitions (never inside PPO policy ratios or used to penalize the sender as if the sender chose not to transmit).
5. **Untrained Benchmark Claims:** Existing `benchmark_evaluator.py` and `analytics/page.tsx` numbers must be replaced by genuinely trained, multi-seed, validation-selected checkpoint evaluations.

---

## 5. Prioritized Execution Plan (Phases 1–11)

1. **Phase 1 — Decouple Headless Environment:** Pure Python continuous-action `WarehouseEnv` (`reset(seed)`/`step(actions)`), deterministic seeding, CLI smoke test.
2. **Phase 2 — Procedural Warehouse Generator:** Parametric layout generator (dimensions, racks, aisles, docks, charging bays), reachability/clearance validator, navigation graph, train/val/test seed splits.
3. **Phase 3 — Dynamic Operations & Local Observation Contract:** Dynamic orders, forklifts, temporary aisle closures, congestion, variable active-agent masks, separated raw reward logging.
4. **Phase 4 — Communication Channel Simulator:** Directed links, Bernoulli + Gilbert-Elliott burst drops, delay scheduler, finite byte/packet queues, sequence numbers, full packet ledger.
5. **Phase 5 — Message Cache, AoI & Stale-State Estimation:** Per-neighbor cache, source-timestamp AoI, constant-velocity predictor + uncertainty covariance $\Sigma(t)$, cache/AoI ablations.
6. **Phase 6 & 7 — Core RL & Communication Baselines:** Fix GAE bootstrapping, rollout storage, multi-agent masks, continuous PPO; implement and verify IPPO, MAPPO (no comm), Dense MAPPO, IC3Net-gate, TarMAC-attention, and TGN-APC-cache baselines.
7. **Phase 8 — R2C-MAPPO (5 Components):** GRU temporal encoder + TTC/conflict risk estimator, risk/info Bernoulli trigger with cooldown, reliability-aware adaptive Top-$K$ router, channel integration, and AoI/stale-state fusion with per-module ablation switches.
8. **Phase 9 — Curriculum, Multi-Seed Training & Ablations:** Stages A–E pilot + full training runs across 5+ seeds, robustness sweeps (loss/delay/burst/bandwidth), unseen layout/fleet tests, statistical CIs.
9. **Phase 10 & 11 — Backend/Frontend Integration & Final Validation:** Checkpoint loading API, real-time procedural layout & comm/AoI visualization, DB-backed analytics plots, full test/build verification, and `README.md` / `RESEARCH_METHOD.md` / `EXPERIMENT_PROTOCOL.md` / `IMPLEMENTATION_STATUS.md` updates.
