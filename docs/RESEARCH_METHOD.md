# R2C-MAPPO Research Methodology (`RESEARCH_METHOD.md`)

**Project:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments  
**Repository Umbrella:** `CommMAPPO` · **Branch:** `main`  
**Proposed Methodology:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient Multi-Agent Proximal Policy Optimization*)

---

## 1. Problem Formulation (Communication-Constrained Dec-POMDP)

We model multi-AMR warehouse coordination as a decentralized partially observable Markov decision process (Dec-POMDP) augmented with a directed, time-varying, unreliable communication graph $G_t = (\mathcal{V}_t, \mathcal{E}_t)$, where $|\mathcal{V}_t| = N_t \le N_{\max} = 8$ denotes the active robot fleet size at episode $t$.

At simulation step $t$:
1. **Global state** $s_t \in \mathbb{R}^{d_s}$ (accessible **only** to the centralized critic during CTDE training).
2. **Local observation** $o_i^t \in \mathbb{R}^{47}$ constructed strictly from local pose/velocity, local task/A* waypoint vector, $K_{\text{nbr}} = 3$ nearest in-range peers, nearest in-range dynamic hazard, $8$-ray geometric LiDAR scan, and local TTC/closure risk indicators.
3. **Continuous movement action** $a_i^{\text{move}, t} \in [-1, 1]^2$ (bounded velocity command integrated with acceleration smoothing $\mathbf{v}_i^{t+1} = 0.55\,\mathbf{v}_i^t + 0.45\,\mathbf{v}_{\max}\,\text{clip}(\mathbf{a}_i^t)$).
4. **Communication decisions** $(g_i^t, K_i^t, \mathcal{R}_i^t)$:
   - Bernoulli event trigger $g_i^t \in \{0, 1\}$
   - Adaptive recipient count $K_i^t \in \{0, \dots, K_{\max}\}$ ($K_{\max} = 3$)
   - Ordered recipient set $\mathcal{R}_i^t \subseteq \mathcal{N}_{\text{cand}}(i, t)$ sampled sequentially without replacement.

---

## 2. Five Integrated R2C-MAPPO Components (`v2 -> v3 / v3.1 / v3.2`)

### Component 1: Temporal Context & Interaction-Risk Estimation (`temporal_encoder.py`, `risk_estimator.py`)
- **Temporal Context Encoder:** Encodes local observations with a compact `GRUCell` ($d_h = 64$):
  $$z_i^t = \text{GRU}(z_i^{t-1}, \phi_{\text{obs}}(o_i^t))$$
- **Interaction-Risk Estimator:** Extracts $6$ deterministic local kinematic risk features (pairwise mate distance, TTC, min LiDAR clearance, closure proximity, own speed magnitude, and urgency) and predicts $(R_i^t, \sigma_i^{\text{risk}, t}) \in [0, 1]^2$ trained via auxiliary BCE/MSE supervision against realized collision/near-miss indicators.
- **`v3.2` Monotonic Urgency Fix (`use_smooth_risk_urgency`):** Because standardized observations yield negative z-scores inside collision proximity (`-2.5` to `-2.9`), clamped urgency `1 - clamp(min_clear, 0, 1)` saturates at `1.0` for `68%–88%` of steps. `smooth_urgency=True` replaces this with `sigmoid(-min_clear)`, preserving strict proximity sensitivity.

### Component 2: Risk- and Information-Aware Event Trigger (`event_trigger.py`)
- **Bernoulli Trigger Head:**
  $$g_i^t \sim \text{Bernoulli}\big(\sigma(\ell_i^t + \alpha_{\text{prior}}(R_i^t - r_{\text{ref}}))\big)$$
  where $\ell_i^t = f_g([z_i^t, R_i^t, \sigma_i^{\text{risk}, t}, \Delta o_i^t, \bar{\Delta}_i^t, \bar{\Sigma}_i^t, \bar{p}_i^t, \text{cd}_i^t])$.
- **Thresholding & Calibrated Sparsity:**
  - `r2c_mappo_v3_1` sets `trigger_eval_threshold=0.65`, transmitting deterministically only when trigger confidence exceeds `0.65` (`~10.7` msgs/ep mean across `12` `N=4` scenarios; scaling up to `25.6` msgs/ep in congested `bottleneck_N8`).
  - `r2c_mappo_v3_2` sets `trigger_risk_prior_coef=2.2`, `trigger_risk_prior_ref=0.55`, `comm_entropy_coef=0.002`, and `trigger_eval_threshold=0.60`, compressing **stochastic** transmissions during training and sampling by **`46.1%–52.3%`**.

### Component 3: Reliability-Aware Recipient Selection & Adaptive Top-K (`recipient_router.py`)
- **Decentralized Candidate Scoring:** For each neighbor $j \ne i$ within `comm_range`, the sender builds candidate features solely from local sensors/cache and causal ACK EWMA reliability:
  $$\mathbf{c}_{ij}^t = [R_{ij}^t,\; \tilde{d}_{ij}^t,\; \tilde{\Delta}_{ij}^t,\; \Sigma_{ij}^t,\; \hat{p}_{ij}^t,\; \text{recency}_{ij}^t]$$
- **Adaptive $K_i^t$ & Vectorized Routing:** Predicts categorical $K_i^t \in \{0, \dots, \min(K_{\max}, |\mathcal{N}_{\text{cand}}|)\}$, samples without replacement with exact conditional log-probabilities $\sum_{m=1}^{K_i^t} \log P(r_m \mid r_{<m})$, and aggregates scores via out-of-place PyTorch `scatter_`. Zero hidden channel Markov state or future drop outcomes leak to senders.

### Component 4: Stochastic Communication Channel Simulator (`link_model.py`, `scheduler.py`, `channel.py`, `metrics.py`)
- Directed per-link reachability, Bernoulli packet drops, Gilbert-Elliott two-state Markov burst drops, stochastic latency queues, finite byte bandwidth caps, TTL expiration, and monotonic `seq_num` checks.
- **Cost Attribution Rule:** Sender costs penalize **attempted** transmissions (`lambda_msg=0.01`, `lambda_byte=0.0001`), while exogenous drops/delays/expirations are environment transitions excluded from PPO policy ratios. `PDR` returns `None` (`N/A`) when `attempted_messages == 0`.

### Component 5: AoI-Aware Message Cache & Stale-State Fusion (`message_cache.py`, `stale_state_estimator.py`)
- Maintains freshest monotonic packet per neighbor with source-timestamp AoI $\Delta_{ij}(t) = t - u_{ij}(t)$, exponential decay weight $w_{ij} = \exp(-\alpha \Delta_{ij}(t))$ ($\alpha = 0.35$, `cache_max_age_steps = 5`), constant-velocity position extrapolation, and uncertainty growth $\Sigma_{ij}(t) = \text{clip}(\Sigma_0 + Q \Delta_{ij}(t), 0, 1)$.
- **Bounded Freshness Gate (`unnorm_freshness_gate=True`):** Scales normalized cache weights by `fresh_gate = clip(sum(w * w_norm), 0, 1)` (`in [0, 1]`, invariant to `N`), ensuring old messages genuinely lose influence instead of renormalizing back to full weight.
- **Raw Re-Encoding & Physical Kinematic Fusion (`v3+`):** Caches compact `12D` sender physical/task/risk state for fresh re-encoding through `R2CMessageEncoder.encode_raw()` (preventing latent representation drift as PPO updates encoder parameters) and fuses `8D` constant-velocity predicted relative kinematics inside `StaleStateContextProjector` (`raw_context_dim = message_dim + 4 + 8 = 24`).

### Training Stabilization (`r2c_mappo.py`)
- **`std_scaled` Value Clipping + Cosine LR (`v3.1`, `v3.2`):** Scales PPO critic value clipping relative to running return standard deviation (`value_clip_mode="std_scaled"`) with cosine learning-rate decay (`lr_schedule="cosine"`, `lr_min_factor=0.15`), raising `500K` critic explained variance from `0.016–0.108` (`v2`/`fixed`) to **`0.695–0.699`**.

---

## 3. Baseline Adaptations & Parity Guarantees

All `7` competing MARL baselines share `WarehouseEnv`, `WarehouseRewardConfig`, `StochasticChannelSimulator`, `MaskedMultiAgentRolloutBuffer`, and `ContinuousActor`:
- **IPPO / MAPPO:** No-communication (`enable_comm=False`) decentralized and centralized-critic continuous PPO baselines.
- **Dense MAPPO:** Unfiltered all-to-all continuous communication (`1,440` msgs/ep at `N=4`, `6,720` at `N=8`).
- **IC3Net-Style MAPPO:** Continuous CTDE adaptation of learned binary communication gating (`gate in {0,1}`).
- **TarMAC-Style MAPPO:** Targeted attention communication (Top-1 routing) without leaking receiver step-$t$ future hidden features.
- **TGN-APC-Style MAPPO:** Per-neighbor cached message reuse with AoI weighting adapted into continuous collision-sensitive warehouse control.
- **MA-DyRoLT-Style MAPPO:** GRU temporal encoding + risk estimation + sparse Top-2 routing adapted without external dataset pretraining.
- **Heuristic-A\*:** Non-RL deterministic grid A\* shortest-path planner reference.
