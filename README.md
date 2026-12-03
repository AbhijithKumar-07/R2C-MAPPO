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
│   └── tests/                 # 72 automated pytest unit & integration tests
├── configs/                   # Reproducible JSON experiment configs
├── scripts/                   # train.py, evaluate.py, run_ablation.py, run_research_suite.py, generate_layouts.py
├── frontend/                  # Next.js 15 Digital Twin (/simulation, /analytics, /algorithms, /training)
├── artifacts/                 # Persisted checkpoints, research_suite/, ablation/, layouts/
└── docs/                      # Audit, status, methodology, protocol, architecture & results report
```

---

## 4. Implementation & Evaluation Status

### (i) Implemented & Automated-Test Verified
- **Backend test suite (`pytest backend/tests -v`):** **72 of 72 tests passing** (covering procedural layouts across 4 presets, variable fleet sizes $N=2..8$, LiDAR vs. racks/walls, Bernoulli/Gilbert-Elliott/delay/queue/TTL channel, source-timestamp AoI & CV prediction, gradient flow across all 5 R2C components, checkpoint round-trip inference, FastAPI & WebSockets).
- **Frontend verification (`npx tsc --noEmit` & `npm run build`):** **0 TypeScript errors**, Next.js 15 production build verified (11/11 routes).
- **Decoupled Simulation & UI:** Training runs headlessly via CLI without FastAPI or WebSockets; `/simulation` explicitly displays `Trained Policy` vs `Heuristic Mode` and loads real `.pt` checkpoints. `/analytics` consumes real backend JSON/DB results with zero hardcoded chart arrays.

### (ii) Pilot Trained & Evaluated (Actual Measured Outputs)
- **Multi-seed pilot suite (`scripts/run_research_suite.py`, 3 seeds, `8,192` steps/seed):** Evaluated `Heuristic-A*`, `IPPO`, `MAPPO`, `Dense MAPPO`, `IC3Net-Style`, `TarMAC-Style`, `TGN-APC-Style`, `MA-DyRoLT-Style`, and `R2C-MAPPO` across 11 channel stress scenarios and 12 layout/fleet combinations. See [RESEARCH_RESULTS_REPORT.md](file:///c:/Users/abhiy/OneDrive/Desktop/R2C-MAPPO/docs/RESEARCH_RESULTS_REPORT.md).
  - `R2C-MAPPO` reduced attempted messages by **97.7%** vs. `Dense MAPPO` (`33.7` vs `1,440.0` msgs/ep) while preserving **`PDR = 1.000`** under `256 B/step` bandwidth limits and `200 ms` delay (vs `0.250` and `0.519` for `Dense MAPPO`).
- **Component ablation suite (`scripts/run_ablation.py`, 2 seeds, `6,144` steps/seed):** Demonstrated that removing risk estimation increases collisions by `+44.3%`, fixed Top-1 increases messages to `153.5/ep`, and `A5_plus_cache_only` outperformed full AoI weighting at the 6k-step pilot budget.

### (iii) Planned / Extended Compute
- High-budget GPU training ($100,000$–$1,000,000+$ environment steps across $5$–$10$ seeds) to achieve full multi-order convergence beyond the CPU pilot budget.

---

## 5. Reproducible Commands

```powershell
# 1. Run complete backend test suite (72 tests)
.\.venv\Scripts\python.exe -m pytest backend/tests -v

# 2. Generate & validate procedural warehouse layouts
.\.venv\Scripts\python.exe scripts/generate_layouts.py --preset medium --count 20

# 3. Headless training (R2C-MAPPO or any baseline)
.\.venv\Scripts\python.exe scripts/train.py --algorithm r2c_mappo --seed 42 --steps 50000 --num-envs 4

# 4. Evaluate checkpoints on held-out test layouts & robustness suite
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoints R2C=artifacts/research_suite/runs/r2c_mappo/seed_42/checkpoints/best_val.pt --include-heuristic --robustness

# 5. Run full multi-seed benchmark & DB sync
.\.venv\Scripts\python.exe scripts/run_research_suite.py --seeds 42 101 202 --steps 8192 --eval-episodes 4 --sync-db

# 6. Run backend FastAPI server & Next.js frontend
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
cd frontend; npm run build; npm run start -- -p 3000
```

---

## 6. Limitations

- **Synthetic Channel Abstraction:** Channel loss, Gilbert-Elliott bursts, latency queues, and bandwidth limits are discrete-time abstractions rather than physical RF propagation models.
- **Simulation-Only Validation:** All results are measured in the continuous 2D warehouse simulator without physical AMR deployment.
- **Pilot Compute Budget:** Multi-seed CPU experiments (`6,144–8,192` steps/seed) validate communication efficiency, PDR robustness, and ablation trends, but longer GPU runs (`100k+` steps) are required for full task-completion convergence.
- **Adapted Baselines:** `IC3Net-Style`, `TarMAC-Style`, `TGN-APC-Style`, and `MA-DyRoLT-Style` are adaptations to continuous warehouse CTDE and should not be cited as literal reproductions of their original discrete/VMAS implementations.
