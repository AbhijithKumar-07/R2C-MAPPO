# CommMAPPO — Project Progress Report

**Umbrella Repository:** `CommMAPPO`  
**Proposed Methodology:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient MAPPO*)  
**Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu  
**Last Updated:** 2026-12-05

---

## Summary of Engineering & Research Milestones Completed

1. **Repository Audit (`Phase 0`):** Audited backend, RL, communication, API, DB, and frontend modules ([IMPLEMENTATION_AUDIT.md](docs/IMPLEMENTATION_AUDIT.md)). Fixed disconnected `Comm-MAPPO` gradients, unshared `actors[0]` indexing in `MAPPO`, truncation bootstrapping, and static analytics tables.
2. **Procedural & Dynamic Warehouse (`Phases 1–3`):** Built headless `WarehouseEnv` (`backend/app/envs/`), `ProceduralLayoutGenerator` (`400+` verified layouts across `small`, `medium`, `large`, `bottleneck`), A\* `NavigationGraph`, dynamic forklifts, temporary aisle closures, stochastic orders, variable fleet sizes (`N in {2,4,6,8}`), and `8`-ray LiDAR (`obs_dim=47`).
3. **Stochastic Channel & AoI Cache (`Phases 4–5`):** Built directed per-link models (Bernoulli & Gilbert-Elliott burst drops), latency queues, byte bandwidth caps, TTL expiry, causal ACK reliability feedback, source-timestamp AoI tracking, and constant-velocity stale-state prediction.
4. **R2C-MAPPO v2 & Continuous Baselines (`Phases 6–9`):** Implemented the 5-component `R2CMAPPOPolicy`, `MaskedMultiAgentRolloutBuffer`, `HeuristicAStarPlanner`, and `7` baselines (`ippo`, `mappo`, `dense_mappo`, `ic3net_mappo`, `tarmac_mappo`, `tgn_apc_mappo`, `ma_dyrolt_mappo`), followed by `100K` (`research_results.json`) and `250K` (`evaluation_250k/`) multi-seed suites.
5. **Post-250K Deep Diagnosis & `R2C-MAPPO v3 / v3.1` Fixes (`Stage 1`, `E0–E10f`):**
   - Diagnosed why `R2C-MAPPO v2` ranked `7th/8` at `250K` (`33.09–34.81` return): normalized stale-cache weight amplification (`w_norm == 1.0`), latent representation drift across PPO updates, missing physical kinematics in `StaleStateContextProjector`, z-scored risk urgency saturation (`68%–88%` clamped to `1.0`), unvectorized router loops, fixed/absent critic clipping, and uncalibrated `0.50` deterministic eval thresholding.
   - Implemented configurable fixes in `R2CConfig` (`unnorm_freshness_gate=True`, `cache_decay_alpha=0.35`, `cache_max_age_steps=5`, `cache_mode="raw_reencode"`, `use_kinematic_fusion=True`, vectorized `scatter_` router, `use_smooth_risk_urgency`, `value_clip_mode="std_scaled"`, `lr_schedule="cosine"`, and `SimulationManager` `state_dim` guard).
   - Validated across `28+` controlled `50K` 3-seed ablations (`E0–E10f`), `100K`, and `250K` progressions (`e10f_250k.csv`: `50.06 ± 2.07` `DET`, ranking `#1` of `8` at `250K`).
6. **Communication-Sparsity Refinement & Complete `500K` Validation (`v3.1` & `v3.2 Sparse`):**
   - Trained `E10g_v32_sparse` (`r2c_mappo_v3_2`: smooth risk urgency, `trigger_risk_prior_coef=2.2`, `trigger_risk_prior_ref=0.55`, `comm_entropy_coef=0.002`), cutting stochastic (`STO`) messages by **`-52.3%` at `250K`** and **`-46.1%` at `500K`** while hitting **`48.70`** peak validation return.
   - Completed `500K` (`500,736` steps × `3` seeds) training across **all `7` baselines + `R2C-MAPPO v3.1` + `R2C-MAPPO v3.2 Sparse`**, and ran full `12`-scenario + `16`-cell paired evaluation (`evaluation_500k_v3/`): **`R2C-MAPPO v3.1 (th=0.65)` ranked `#1` overall (`53.51` mean return, `10.7` msgs/ep, `0.932` PDR, `40.05` on `bottleneck_N8`)**.
7. **Digital Twin Integration, QA & Single-Branch `main` Release:** Verified passing backend tests (`pytest -q`), `SimulationManager` loading `500K` `v3.1`/`v3.2` checkpoints, updated documentation, and consolidated cleanly into `main`.
8. **Bottleneck `N=6` Proof & `R2C-MAPPO v4` Experimental Exploration (`Phase 14`):**
   - Added [evaluate_bottleneck_stress.py](scripts/evaluate_bottleneck_stress.py) (`evaluation_500k_bottleneck/`): `R2C-MAPPO v3.1 (th=0.65)` ranked **#1 across all `7` `bottleneck N=6` regimes** (`42.58–49.89` return, `5.0–15.1` msgs/ep, `1.000` PDR on `bw_256B` vs. `Dense` `0.100`, `+4.17` over `IPPO` on `ideal`).
   - Built `r2c_mappo_v4` (`use_e2e_raw_comm_grad`, zero-byte peer waypoint intent, `use_sender_need_trigger`, hinged Lagrangian rate control) and ablated `E11a–E11f` at `50K` (`80` passing tests), proving sparse comm cuts collisions `-28.8%` to `-39.1%` while confirming `v3.1` remains the Pareto champion ([r2c_mappo_v4_design_and_ablation.md](artifacts/research_suite/reports/r2c_mappo_v4_design_and_ablation.md)).

For full numbers, see [r2c_mappo_full_architecture_audit_and_improvement.md](artifacts/research_suite/reports/r2c_mappo_full_architecture_audit_and_improvement.md) and [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).
