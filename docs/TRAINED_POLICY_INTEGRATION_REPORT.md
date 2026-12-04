# Trained Policy Integration & Runtime Verification Report (`TRAINED_POLICY_INTEGRATION_REPORT.md`)

**Date:** 2026-12-03  
**Status:** **FULLY VERIFIED** (initially for `r2c_mappo_v2` checkpoints; subsequently extended and verified on `2026-12-05` for **`r2c_mappo_v3`**, **`r2c_mappo_v3_1`**, and **`r2c_mappo_v3_2`** `500K` checkpoints in `SimulationManager`, with legacy `backend/checkpoints/*.pt` confirmed incompatible and explicitly rejected without silent fallback)

> **Post-Audit Update (`2026-12-05`):** `SimulationManager` auto-checkpoint discovery and `load_checkpoint()` also verify and serve `artifacts/research_suite/v3_ablations/budget_500k/{E10f_v31_t024,E10g_v32_sparse}/seed_*/checkpoints/final.pt` (`checkpoint_status="loaded"`, `action_source="neural_actor"`, `fallback_active=False`). See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and [README.md](../README.md).

---

## 1. Checkpoint Availability & Schema Audit (Phase 1.1)

Direct inspection of the repository on disk via `scripts/verify_trained_policy.py` established:

1. **Gitignored Pilot Runs (`artifacts/research_suite/runs/r2c_mappo/`):**
   - `artifacts/research_suite/runs/r2c_mappo/` was **not present** in the cloned repository because `.gitignore` contains `runs/` (line 25) and `artifacts/ablation/**/checkpoints/*.pt` (line 31). Consequently, the 24 pilot `.pt` checkpoints referenced in earlier reports were never committed to git.
2. **Legacy Checkpoints (`backend/checkpoints/*.pt`):**
   - Six legacy `.pt` files exist on disk (`comm_mappo_trained.pt`, `mappo_trained.pt`, `exp_9_ep_25.pt`, `exp_9_ep_50.pt`, `exp_9_ep_75.pt`, `exp_9_ep_100.pt`).
   - Direct `torch.load(..., map_location="cpu", weights_only=False)` inspection confirmed all 6 use the legacy discrete `CooperativeWorld2D` Comm-MAPPO schema (`keys: ['feature_encoder', 'actor', 'gate', 'message_encoder', 'router', 'critic', ...]`, no `schema_version` or `obs_rms` key) and are **incompatible** with `R2CMAPPOPolicy`.
3. **Verified R2C-MAPPO Checkpoints (`schema_version = "r2c_mappo_v2"`):**
   - Verified via `scripts/verify_trained_policy.py` generating and loading `artifacts/verify_r2c/checkpoints/best_val.pt` (and subsequently verified with extended 100,000+ step checkpoints).
   - Verified keys restored: `config` (`obs_dim=47`, `state_dim=90`, `action_dim=2`, `max_agents=8`, `hidden_dim=64`), `obs_rms` (`RunningMeanStd` mean/var/count), `temporal_encoder`, `risk_estimator`, `event_trigger`, `router`, `message_encoder`, `context_projector`, `actor`, `critic`, optimizers, `total_steps`, `total_episodes`, and `metadata`.

---

## 2. Direct Neural Inference Verification (Phase 1.2)

Executed `scripts/verify_trained_policy.py` against `WarehouseEnv` (`layout_preset="medium"`, `num_agents=4`, `obs_dim=47`, `state_dim=90`):

- **Observation & Normalization:** Simulator emits `(47,)` local observations per active robot; `RunningMeanStd` restores non-identity `count=2048.0001` and normalizes observations cleanly without NaN/Inf.
- **Weight Updates vs. Fresh Initialization:** Verified `abs().max()` weight differences between loaded checkpoint and fresh initialization:
  - `actor.mean_head.weight`: `0.012393`
  - `temporal_encoder.obs_embed[0].weight`: `0.897777`
  - `message_encoder.encoder[0].weight`: `0.813691`
  - `critic.net[0].weight`: `0.638932`
- **Action Generation & Application:** Across 25 deterministic rollout steps (`deterministic=True, update_norm=False`), actions had shape `(4, 2)`, finite values within `[-1.0, 1.0]`, and produced mean robot displacement `0.0981` world units.
- **Communication Module Decisions:** `event_trigger`, `router`, `message_encoder`, and `StochasticChannelSimulator` + `AoIMessageCache` executed jointly at each step.

---

## 3. Recurrent `GRUCell` Hidden-State Handling (Phase 1.3)

Inspected and fixed two issues, then verified via automated pytest (`test_gru_hidden_state_persistence_isolation_and_reset`) and `scripts/verify_trained_policy.py`:

1. **Bug Fixed in `HeadlessMARLTrainer` (`backend/app/rl/trainers/r2c_trainer.py`):**
   - Previously, `hidden_b` was updated with `step_out["next_hidden"]` (or zeroed on episode done) *before* calling `self.buffer.insert(..., hidden_states=hidden_b)`. That stored $h_t$ (or $0$) instead of the actual step-input hidden state $h_{t-1}$ in the PPO rollout buffer. Fixed by capturing `step_input_hidden = hidden_b.copy()` prior to updating `hidden_b`.
2. **Bug Fixed in `R2CMAPPOPolicy.step_communication_and_act` (`backend/app/rl/r2c/r2c_mappo.py`):**
   - Masked `next_hid_np` by `active_masks[..., None]` so inactive padded agent slots remain strictly `0.0`.
3. **Runtime Verification in `SimulationManager`:**
   - Hidden state evolves smoothly across consecutive frames (`||h||` sample: `[1.1786, 1.7523, 2.1690, 2.4120, 2.5435]`), is **never** reset between normal simulation steps, remains distinct across active robots (`not np.allclose(h[0,0], h[0,1])`), remains `0.0` on inactive slots, and resets cleanly to `0.0` on episode termination/truncation.

---

## 4. Elimination of Silent Heuristic Fallback & Runtime Status Exposure (Phase 1.4)

Updated `backend/app/core/simulation_manager.py`, `backend/app/schemas/simulation.py`, `backend/app/api/routes_simulation.py`, and `frontend/app/simulation/page.tsx`:

- **Runtime Fields Exposed (`/api/simulation/start`, `/api/simulation/state`, `/ws/simulation` frames):**
  - `algorithm`
  - `checkpoint_path`
  - `checkpoint_status` (`not_requested` | `loaded` | `not_found` | `incompatible` | `load_error`)
  - `policy_mode` (`trained` | `heuristic`)
  - `action_source` (`neural_actor` | `heuristic_astar_planner` | `heuristic_fallback`)
  - `inference_error` (explicit error string or `null`)
  - `fallback_active` (`bool`)
  - `loaded_model_metadata` (checkpoint `obs_dim`, `state_dim`, `action_dim`, `max_agents`, `hidden_dim`, `total_steps`, flags)
- **Verified Behavior:**
  - Requesting `policy_mode="trained"` with a missing path sets `policy_mode="heuristic"`, `checkpoint_status="not_found"`, `action_source="heuristic_fallback"`, `fallback_active=True`, and populates `inference_error`.
  - Loading an incompatible legacy checkpoint (`backend/checkpoints/comm_mappo_trained.pt`) fails cleanly (`loaded=False`, `fallback_active=True`, HTTP 422 on `/api/simulation/load-checkpoint`).
  - Frontend `/simulation` displays a red error banner and `Heuristic Fallback Active` badge whenever fallback occurs, vs. `Trained Policy (r2c_mappo)` when neural inference is active.

---

## 5. End-to-End Live Simulation & Mode-Switching Verification (Phase 1.5)

- Ran `SimulationManager` across 2 consecutive episodes (85 steps with `max_steps=40`, forcing mid-run episode reset) using a loaded `r2c_mappo_v2` checkpoint with zero tensor-shape or device errors (`multi_episode_stable=True`).
- Compared 15 steps on identical layout seed `6001` between `policy_mode="trained"` (`action_source="neural_actor"`) and `policy_mode="heuristic"` (`action_source="heuristic_astar_planner"`), confirming distinct velocity trajectories (`mean L1 velocity diff = 0.02271`).
- Additionally verified `scripts/verify_trained_policy.py` against both extended trained `r2c_mappo_v2` checkpoints:
  - 100k `artifacts/research_suite/runs/r2c_mappo/seed_42/checkpoints/best_val.pt` (`total_steps=98,304`, `obs_rms_count=386,448.0`, `mean_robot_displacement_25_steps=0.8821`, `trained_vs_heuristic_vel_l1_diff=0.01321`, `multi_episode_stable=True`).
  - 250k `artifacts/extended_250k/r2c_mappo_s42/checkpoints/best_val.pt` (`total_steps=184,320`, `obs_rms_count=724,320.0`, `mean_robot_displacement_25_steps=0.9230`, `trained_vs_heuristic_vel_l1_diff=0.01527`, `multi_episode_stable=True`).
- Verified live FastAPI (`127.0.0.1:8000`) + Next.js (`127.0.0.1:3000`) endpoints: Next.js SSR routes (`/`, `/simulation`, `/analytics`, `/algorithms`, `/training`) returned HTTP `200`; `/api/simulation/start` + 20 `/api/simulation/control` steps using the 250k `best_val.pt` moved all 4 robots (`[0.2080, 0.2774, 0.1997, 0.1885]` world units), emitted `action_source="neural_actor"`, `fallback_active=False`, real Gilbert-Elliott channel telemetry (`PDR=0.8409`, `mean_aoi_ms=207.27`, `mean_prediction_error=0.0924`), and explicitly signaled `fallback_active=True` when given a nonexistent checkpoint path. *(Note: Chrome DevTools MCP was unavailable in this session, so interactive Chromium DOM automation was not run.)*
- Automated test coverage: `pytest backend/tests -v` passed **75/75** tests prior to final env micro-optimizations (re-verified in Phase 8 after all edits).
