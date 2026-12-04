# R2C-MAPPO System Architecture (`ARCHITECTURE.md`)

**Umbrella Repository:** `CommMAPPO`  
**Proposed Algorithm:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient Multi-Agent Proximal Policy Optimization*, presets `r2c_mappo` [`v2`], `r2c_mappo_v3`, `r2c_mappo_v3_1`, `r2c_mappo_v3_2`)

---

## 1. End-to-End Decoupled Pipeline

Training and evaluation execute headlessly in Python without FastAPI, WebSockets, or a browser. The FastAPI/Next.js digital twin consumes persisted `.pt` checkpoints, SQLite experiment records, and evaluation JSON/CSV summaries.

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
|    message_cache.py (source-timestamp AoI, unnorm freshness gate,           |
|                      CV stale-state pred, covariance uncertainty Sigma_ij)  |
+-------------------------------------+---------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 3. R2C-MAPPO v3/v3.1/v3.2 & Baselines (backend/app/rl/)                     |
|    r2c/: temporal_encoder (GRU 47->64)                                      |
|          -> risk_estimator (6D risk + optional smooth sigmoid(-min_clear))  |
|          -> event_trigger (Bernoulli + calibrated risk prior + eval_thresh) |
|          -> recipient_router (vectorized scatter_ Top-K without replacement)|
|          -> stale_state_estimator (12D raw_reencode + 8D CV kinematics)     |
|          -> ContinuousActor + std_scaled ValueClip CentralizedCritic        |
|    masked_buffer.py (GAE, truncation bootstrap, active masks, old log-probs)|
|    r2c_trainer.py (cosine LR, vectorized rollouts, val checkpoints) -> .pt  |
+-------------------------------------+---------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 4. Evaluation, Backend API & Next.js 15 Digital Twin                        |
|    evaluation/suite.py -> evaluation_{250k,500k_v3}/ & v3_ablations/       |
|    simulation_manager.py (trained .pt + obs/state_dim guard vs heuristic)   |
|    Next.js 15 UI (/simulation, /analytics, /algorithms, /training) + 20Hz WS|
+-----------------------------------------------------------------------------+
```

---

## 2. Architecture Enhancements (`v2 -> v3 -> v3.1 -> v3.2 -> Experimental v4`)

| Module | `v2` (`r2c_mappo`) | `v3` (`r2c_mappo_v3`) | `v3.1` (`r2c_mappo_v3_1`, Champion) | `v3.2` (`r2c_mappo_v3_2`) | `v4` (`r2c_mappo_v4`, Experimental) |
|---|---|---|---|---|---|
| `AoIMessageCache` | Normalized `w_norm`, `alpha=0.25`, `max_age=10` | `unnorm_freshness_gate=True`, `alpha=0.35`, `max_age=5` | `unnorm_freshness_gate=True`, `alpha=0.35`, `max_age=5` | `unnorm_freshness_gate=True`, `alpha=0.35`, `max_age=5` | Same (`raw_reencode`, `alpha=0.35`, `max_age=5`) |
| `R2CMessageEncoder` & `StaleStateContextProjector` | `cache_mode="latent"`, `kinematic_dim=0` | `cache_mode="raw_reencode"` (`12D`), `kinematic_dim=8` | `cache_mode="raw_reencode"` (`12D`), `kinematic_dim=8` | `cache_mode="raw_reencode"` (`12D`), `kinematic_dim=8` | `use_e2e_raw_comm_grad=True`, `kinematic_dim=12` (`+4D` zero-byte peer intent) |
| `ReliabilityAwareAdaptiveRouter` | Python row `.tolist()` loop | Vectorized out-of-place `scatter_` | Vectorized out-of-place `scatter_` | Vectorized out-of-place `scatter_` | Vectorized out-of-place `scatter_` |
| `InteractionRiskEstimator` | Clamped `urgency` | Clamped `urgency` | Clamped `urgency` | `smooth_urgency=True` (`sigmoid(-min_clear)`) | `smooth_urgency=True` |
| `RiskInfoEventTrigger` | `prior_coef=0.0`, `eval_threshold=0.50` | `prior_coef=0.0`, `eval_threshold=0.24` | `prior_coef=0.0`, `eval_threshold=0.65` | `prior_coef=2.2`, `ref=0.55`, `comm_ent=0.002`, `eval_threshold=0.60` | `use_sender_need=True` (`+3D`: `max_pair_risk`, `tx_staleness`, `in_range_frac`), hinged Lagrangian dual |
| Critic Value Clip & LR | `use_value_clip=False`, `constant` LR | `fixed ±0.2` vclip, `cosine` LR | `std_scaled` vclip, `cosine` LR | `std_scaled` vclip, `cosine` LR | `std_scaled` vclip, `cosine` LR |

*(Note: `50K` ablations `E11a–E11f` in [r2c_mappo_v4_design_and_ablation.md](../artifacts/research_suite/reports/r2c_mappo_v4_design_and_ablation.md) confirmed `E11e` improves over `E11d` via E2E intent, while **`r2c_mappo_v3_1` (`E10f`, `th=0.65`)** remains the primary recommended preset based on complete `500K` evaluations.)*

---

## 3. Decentralization, Attribution & Inference Contracts

1. **No Global State at Execution:** Decentralized actors read only local `obs` (`dim=47`), GRU hidden state `z_i^t` (`dim=64`), delivered/re-encoded neighbor messages with bounded freshness & predicted `8D` relative kinematics, and causal ACK EWMA link reliability. Global state `s_t` is fed **only** to the centralized critic during CTDE training.
2. **UI WebSocket != Radio Channel:** `/ws/simulation` streams telemetry frames to the Next.js frontend at `20 Hz`. Inter-agent radio transmissions are routed exclusively by `StochasticChannelSimulator`.
3. **Policy vs. Environment Attribution:** PPO policy ratios cover only policy-sampled movement, Bernoulli gate, adaptive $K$, and sequential recipient selections. Exogenous channel drops, queue overflows, and latencies are environment transitions and never enter PPO ratios. Sender costs (`lambda_msg=0.01`, `lambda_byte=0.0001`) penalize **attempted** transmissions/bytes.
4. **Digital Twin Dimension & Schema Safety:** `SimulationManager.load_checkpoint()` verifies `obs_dim`, `action_dim == 2`, `max_agents >= num_agents`, and centralized `state_dim == env.state_dim`, refusing mismatched checkpoints cleanly (`checkpoint_status="incompatible"`, `fallback_active=True`).
