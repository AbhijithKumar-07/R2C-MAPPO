# R2C-MAPPO System Architecture (`ARCHITECTURE.md`)

**Umbrella Repository:** `CommMAPPO`  
**Proposed Algorithm:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient Multi-Agent Proximal Policy Optimization*)

---

## 1. End-to-End Decoupled Pipeline

Training and evaluation execute headlessly in Python without FastAPI, WebSockets, or a browser. The FastAPI/Next.js digital twin consumes persisted checkpoints, SQLite experiment records, and evaluation outputs.

```text
+-----------------------------------------------------------------------------+
| 1. Headless Procedural Dynamic Environment (backend/app/envs/)              |
|    layout_generator.py -> geometry.py (racks, stations, A* NavigationGraph) |
|    traffic.py (forklifts, aisle closures) + task_generator.py (orders)      |
|    sensors.py (8-ray LiDAR vs walls/racks/peers + strictly local obs dim=47)|
|    warehouse_env.py (continuous 2D kinematics, variable fleet N<=8, masks)  |
+-------------------------------------+---------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 2. Stochastic Channel & AoI Cache (backend/app/communication/)              |
|    link_model.py (directed links, Bernoulli + Gilbert-Elliott burst drops)  |
|    scheduler.py (delay queue, finite byte bandwidth, TTL expiry, seq_num)   |
|    channel.py + metrics.py (attempted vs delivered/dropped/expired ledger)  |
|    message_cache.py (source-timestamp AoI, CV stale-state pred, uncertainty)|
+-------------------------------------+---------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 3. R2C-MAPPO & Baselines (backend/app/rl/)                                  |
|    r2c/: temporal_encoder (GRU) -> risk_estimator (TTC + aux loss)          |
|          -> event_trigger (Bernoulli + cooldown) -> recipient_router (Top-K)|
|          -> stale_state_estimator (AoI fusion) -> ContinuousActor + Critic  |
|    masked_buffer.py (GAE, truncation bootstrap, active masks, old log-probs)|
|    r2c_trainer.py (vectorized rollouts, val checkpointing) -> .pt files     |
+-------------------------------------+---------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 4. Evaluation, Backend API & Next.js 15 Digital Twin                        |
|    evaluation/suite.py -> artifacts/{research_suite,ablation}/ + SQLite DB  |
|    simulation_manager.py (trained .pt inference OR explicit heuristic mode) |
|    Next.js 15 UI (/simulation, /analytics, /algorithms, /training) + 20Hz WS|
+-----------------------------------------------------------------------------+
```

---

## 2. Decentralization & Attribution Contracts

1. **No Global State at Execution:** Decentralized actors read only local `obs` (dim=47), GRU hidden state `z_i^t`, actually delivered cached messages, and causal ACK EWMA link reliability. Global state `s_t` is fed **only** to the centralized critic during training.
2. **UI WebSocket != Radio Channel:** `/ws/simulation` streams telemetry snapshots to the browser at 20 Hz. Inter-agent radio transmissions are routed solely by `StochasticChannelSimulator`.
3. **Policy vs. Environment Attribution:** PPO policy ratios include only policy-sampled movement, Bernoulli gate, adaptive $K$, and sequential recipient selections. Exogenous channel drops, queue overflows, and latencies are environment transitions and never contaminate PPO ratios. Sender resource costs (`lambda_msg`, `lambda_byte`) penalize attempted transmissions/bytes.
