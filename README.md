# CommMAPPO — R2C-MAPPO Research Platform

**Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments**  
**Department of Computer Science and Engineering — Indian Institute of Information Technology Ranchi (IIIT Ranchi)**  
**Academic Session:** 2026–2027  
**Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu

---

## 1. Project Identity

- **Repository / Umbrella:** `CommMAPPO`
- **Proposed Methodology:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient Multi-Agent Proximal Policy Optimization*)
- **Core Framework:** Centralized Training with Decentralized Execution (CTDE) built on MAPPO with continuous 2D robot control in procedurally generated, operationally dynamic warehouses.

---

## 2. R2C-MAPPO Architecture (Five Integrated Components)

1. **Component 1 — Temporal Context & Interaction-Risk Estimation** ([temporal_encoder.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/rl/r2c/temporal_encoder.py), [risk_estimator.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/rl/r2c/risk_estimator.py)):
   - Compact `GRUCell` temporal encoder over local observations (`obs_dim=47`, `hidden_dim=64`).
   - Deterministic local TTC / closing-speed / minimum-separation / LiDAR / aisle-closure features + auxiliary supervised interaction-risk head.
2. **Component 2 — Risk- and Information-Aware Event Trigger** ([event_trigger.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/rl/r2c/event_trigger.py)):
   - Bernoulli policy head conditioned on temporal latent state, estimated interaction risk, observation novelty, neighbor AoI/uncertainty, causal link reliability, and cooldown state.
3. **Component 3 — Reliability-Aware Recipient Selection & Adaptive Top-K** ([recipient_router.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/rl/r2c/recipient_router.py)):
   - Decentralized sender-side scoring over candidate neighbors using pairwise risk, distance, AoI need, uncertainty, and causal ACK reliability (no future/global state leakage).
   - Adaptive recipient count $K_i^t \in \{0, \dots, K_{\max}\}$ with sequential without-replacement sampling and exact PPO conditional log-probabilities.
4. **Component 4 — Stochastic Communication Channel Simulator** ([channel.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/communication/channel.py), [link_model.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/communication/link_model.py), [scheduler.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/communication/scheduler.py)):
   - Directed per-link modeling with independent Bernoulli drops, two-state Gilbert-Elliott burst outages, latency queues, finite byte bandwidth, TTL expiration, and sequence numbers.
   - Separates sender-attempted resource costs from exogenous channel drops, queue overflows, and expirations.
5. **Component 5 — AoI-Aware Message Cache & Stale-State Estimation** ([message_cache.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/communication/message_cache.py), [stale_state_estimator.py](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/backend/app/rl/r2c/stale_state_estimator.py)):
   - Per-neighbor cache storing freshest accepted packet, source-timestamp AoI $\Delta_{ij}(t) = t - u_{ij}$, cache expiration, and constant-velocity stale-state prediction with covariance growth $\Sigma_{ij}(t) = \Sigma_0 + Q \Delta_{ij}(t)$.

---

## 3. Repository Structure

```text
CommMAPPO/
├── backend/
│   ├── app/
│   │   ├── envs/              # Headless procedural warehouse, layout generator, A* nav graph, traffic, tasks, LiDAR
│   │   ├── communication/     # Directed link model, delay/BW scheduler, channel simulator, AoI cache & metrics
│   │   ├── rl/
│   │   │   ├── r2c/           # R2C-MAPPO 5 components + unified R2CMAPPOPolicy
│   │   │   ├── baselines/     # Heuristic-A* planner + continuous baseline adapters
│   │   │   ├── trainers/      # Headless vectorized MARL trainer + validation checkpointing
│   │   │   ├── common/        # ContinuousActor, CentralizedValueCritic, RunningMeanStd, MaskedBuffer
│   │   │   └── algorithms/    # Legacy discrete IPPO, MAPPO, Comm-MAPPO, QMIX
│   │   ├── evaluation/        # Held-out robustness & generalization evaluation suite
│   │   ├── core/              # SimulationManager (trained .pt vs heuristic mode), TrainingManager
│   │   ├── api/               # FastAPI REST endpoints (/simulation, /training, /experiments, /algorithms)
│   │   └── db/                # SQLAlchemy ORM (experiments, metrics, evaluations, checkpoints)
│   └── tests/                 # Automated pytest unit & integration tests
├── configs/                   # Reproducible JSON experiment configs
├── scripts/                   # train.py, evaluate.py, run_ablation.py, run_research_suite.py, verify_trained_policy.py
├── frontend/                  # Next.js 15 Digital Twin (/simulation, /analytics, /algorithms, /training)
├── artifacts/                 # Persisted checkpoints, research_suite/, ablation/, extended_250k/, layouts/
└── docs/                      # Audit, status, integration, extended training, and validation reports
```

---

## 4. Implementation & Evaluation Status

### (i) Implemented & Automated-Test / Runtime Verified
- **Backend test suite (`pytest backend/tests -v`):** Covers procedural layouts across 4 presets, variable fleet sizes $N=2..8$, LiDAR vs. racks/walls, Bernoulli/Gilbert-Elliott/delay/queue/TTL channel, undefined (`None`/`N/A`) PDR on zero transmissions, source-timestamp AoI & CV prediction, gradient flow across all 5 R2C components (including auxiliary message reconstruction), GRU hidden-state persistence/isolation/reset, explicit fallback error signaling, FastAPI & WebSockets.
- **Frontend verification (`npx tsc --noEmit` & `npm run build`):** **0 TypeScript errors**, Next.js 15 production build verified (11/11 routes); live Next.js + FastAPI HTTP/API integration verified against real 100k & 250k `.pt` checkpoints.
- **Decoupled Simulation & UI:** Training runs headlessly via CLI without FastAPI or WebSockets; `/simulation` explicitly displays `Trained Policy (r2c_mappo)` vs `Heuristic Mode` (`fallback_active`, `action_source`, `inference_error`) and loads real `.pt` checkpoints. `/analytics` consumes persisted SQLite experiments + backend `research_results.json` & `ablation_results.json`.

### (ii) Higher-Budget Trained & Validated Results (Measured Outputs)
- **Multi-seed 100k suite ([research_results.json](file:///c:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/research_suite/research_results.json), [EXTENDED_TRAINING_REPORT.md](file:///c:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/docs/EXTENDED_TRAINING_REPORT.md), [FINAL_EXPERIMENTAL_VALIDATION.md](file:///c:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/docs/FINAL_EXPERIMENTAL_VALIDATION.md)):** Trained all `8` algorithms (`ippo`, `mappo`, `dense_mappo`, `ic3net_mappo`, `tarmac_mappo`, `tgn_apc_mappo`, `ma_dyrolt_mappo`, `r2c_mappo`) across `3` seeds `[42, 101, 202]` for **`101,376` steps/seed** (`24` saved `.pt` checkpoints) and evaluated across `11` channel conditions × `8` held-out test episodes + `16` layout/fleet combinations (`N ∈ {2,4,6,8}`).
  - `R2C-MAPPO` reduced attempted messages by **98.8%** vs. `Dense MAPPO` (`17.2` vs `1,440.0` msgs/ep in `ideal`) and **96.4%** vs. `TarMAC-Style MAPPO` (`480.0` msgs/ep), preserving **`PDR = 1.000`** with **0 queue drops** under strict `256 B/step` bandwidth limits (vs `0.250` / `1,067` queue drops for `Dense MAPPO`).
  - Under congested `bottleneck` (`N=8`), `R2C-MAPPO` achieved `+17.39` return (`5.17` orders, `57.06` msgs) while `Dense MAPPO` degraded to `-3.58` return (`6,720` msgs).
- **Stage 2 250k `r2c_mappo` extension (`seed=42`, [evaluation_summary.csv](file:///c:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/extended_250k/evaluation_summary.csv)):** Resumed `r2c_mappo` to **`250,368` steps** (`best_val_return=36.255`), reaching **`37.67–40.30` return** and **`4.38–4.75` orders/ep** on `N=4` stress scenarios (matching `Heuristic-A*` at `4.63` orders/ep) and **`7.13` orders/ep** at `N=8` (vs `7.00` for `Heuristic-A*`).
- **Component ablation suite (`scripts/run_ablation.py`, 2 seeds, `50,688` steps/seed, [ablation_summary.csv](file:///c:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/artifacts/ablation/ablation_summary.csv)):** Across `11` variants, removing risk features (`R1_no_risk`) collapsed event triggering to `0.0` msgs/ep, while full `A6_full_r2c_mappo` (`6.37` ret, `0.94` ord) outperformed raw stale caching without AoI prediction (`A5_plus_cache_only` / `R4_no_aoi_pred`: `3.63` ret, `0.63` ord), reversing the pre-fix 6k pilot failure.
- *Historical Reference:* Pre-fix `6k/8k` pilot findings and discovered issues are documented in [RESEARCH_RESULTS_REPORT.md](file:///c:/Users/saisw/OneDrive/Desktop/R2C-MAPPO/docs/RESEARCH_RESULTS_REPORT.md).

---

## 5. Reproducible Commands

```powershell
# 1. Run complete backend test suite
.\.venv\Scripts\python.exe -m pytest backend/tests -v

# 2. Verify neural policy & GRU inference on a trained checkpoint
.\.venv\Scripts\python.exe scripts/verify_trained_policy.py artifacts/research_suite/runs/r2c_mappo/seed_42/checkpoints/best_val.pt

# 3. Headless training (R2C-MAPPO or any baseline)
.\.venv\Scripts\python.exe scripts/train.py --algorithm r2c_mappo --seed 42 --steps 100000 --num-envs 12 --rollout-steps 128 --max-steps 120 --device cpu

# 4. Evaluate checkpoints on held-out test layouts & robustness suite
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoints R2C=artifacts/extended_250k/r2c_mappo_s42/checkpoints/best_val.pt --include-heuristic --robustness --fleet-sweep 2 4 6 8

# 5. Run full multi-seed benchmark & DB sync
.\.venv\Scripts\python.exe scripts/run_research_suite.py --seeds 42 101 202 --steps 101376 --num-envs 12 --max-steps 120 --eval-episodes 8 --device cpu --sync-db

# 6. Run backend FastAPI server & Next.js frontend
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000
cd frontend; npm run build; npm run start -- -p 3000
```

---

## 6. Limitations

- **Synthetic Channel Abstraction:** Channel loss, Gilbert-Elliott bursts, latency queues, and bandwidth limits are discrete-time abstractions rather than physical RF propagation models.
- **Simulation-Only Validation:** All results are measured in the continuous 2D warehouse simulator without physical AMR deployment.
- **Asymmetric Stage 2 Budget:** Fair multi-seed (`n=3`) comparisons across all `8` algorithms are measured at `101,376` steps/seed; the `250k` extension was run on `r2c_mappo` (`seed=42`) only (`5+` seeds at `250k` across all baselines remains future GPU/cluster compute).
- **50k Ablation Horizon:** Higher-capacity full R2C-MAPPO modules continue improving well past `50k` steps (`29.35` at `100k` -> `40.08` at `250k`), whereas simpler trigger variants (`A2`) peak earlier at `50k`.
- **Adapted Baselines:** `IC3Net-Style`, `TarMAC-Style`, `TGN-APC-Style`, and `MA-DyRoLT-Style` are adaptations to continuous warehouse CTDE and should not be cited as literal reproductions of their original discrete/VMAS implementations.
