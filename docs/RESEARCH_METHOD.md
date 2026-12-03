# R2C-MAPPO Research Methodology (`RESEARCH_METHOD.md`)

**Project:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments  
**Repository Umbrella:** `CommMAPPO`  
**Proposed Methodology:** **R2C-MAPPO** (*Reliability- and Risk-Aware Communication-Efficient Multi-Agent Proximal Policy Optimization*)

---

## 1. Problem Formulation (Communication-Constrained Dec-POMDP)

We model multi-AMR warehouse coordination as a decentralized partially observable Markov decision process (Dec-POMDP) augmented with a directed, time-varying, unreliable communication graph $G_t = (\mathcal{V}_t, \mathcal{E}_t)$, where $|\mathcal{V}_t| = N_t \le N_{\max}$ denotes the active robot fleet size at episode $t$.

At simulation step $t$:
1. **Global state** $s_t \in \mathbb{R}^{d_s}$ (accessible **only** to the centralized critic during training).
2. **Local observation** $o_i^t \in \mathbb{R}^{47}$ constructed strictly from local pose/velocity, local task/A* waypoint vector, $K_{\text{nbr}} = 3$ nearest in-range peers, nearest in-range dynamic hazard, $8$-ray geometric LiDAR scan, and local TTC/closure risk indicators.
3. **Continuous movement action** $a_i^{\text{move}, t} \in [-1, 1]^2$ (bounded velocity command integrated with acceleration smoothing $\mathbf{v}_i^{t+1} = 0.55\,\mathbf{v}_i^t + 0.45\,\mathbf{v}_{\max} \text{clip}(\mathbf{a}_i^t)$).
4. **Communication decisions** $(g_i^t, K_i^t, \mathcal{R}_i^t)$:
   - Event trigger $g_i^t \in \{0, 1\}$
   - Adaptive recipient count $K_i^t \in \{0, \dots, K_{\max}\}$
   - Ordered recipient set $\mathcal{R}_i^t \subseteq \mathcal{N}_{\text{cand}}(i, t)$ without replacement.

---

## 2. Five Integrated R2C-MAPPO Components

### Component 1: Temporal Context & Interaction-Risk Estimation (`temporal_encoder.py`, `risk_estimator.py`)
- **Temporal Context Encoder:** Encodes local observations with a compact `GRUCell` ($d_h = 64$):
  $$z_i^t = \text{GRU}(z_i^{t-1}, \phi_{\text{obs}}(o_i^t))$$
- **Interaction-Risk Estimator:** Extracts deterministic local kinematic features (closing speed, clamped TTC, predicted minimum separation $d_{\min}$, minimum LiDAR clearance, aisle closure flag) and applies a learned risk head outputting $R_i^t \in [0, 1]$ and risk uncertainty $\sigma_i^{\text{risk}, t} \in [0, 1]$, trained via auxiliary binary cross-entropy against realized collision/near-miss indicators.

### Component 2: Risk- and Information-Aware Event Trigger (`event_trigger.py`)
- Bernoulli trigger head:
  $$g_i^t \sim \text{Bernoulli}\big(\sigma(f_g([z_i^t, R_i^t, \sigma_i^{\text{risk}, t}, \Delta o_i^t, \bar{\Delta}_i^t, \bar{\Sigma}_i^t, \bar{p}_i^t, \text{cd}_i^t]))\big)$$
- Optional engineering cooldown `min_cooldown_steps` overrides $g_i^t \leftarrow 0$ and zeroes the gate log-probability during cooldown steps so non-policy overrides never corrupt PPO gradients.

### Component 3: Reliability-Aware Recipient Selection & Adaptive Top-K (`recipient_router.py`)
- **Decentralized Candidate Scoring:** For each candidate neighbor $j \ne i$ within `comm_range`, the sender constructs a strictly sender-side feature vector using **only** locally sensed or cached neighbor state and causal ACK feedback:
  $$\mathbf{c}_{ij}^t = [R_{ij}^t,\; \tilde{d}_{ij}^t,\; \tilde{\Delta}_{ij}^t,\; \Sigma_{ij}^t,\; \hat{p}_{ij}^t,\; \text{recency}_{ij}^t]$$
  Pairwise score $S_{ij}^t = f_{\text{pair}}([z_i^t, \mathbf{c}_{ij}^t])$.
- **Adaptive $K_i^t$ & Sequential Sampling:** Predicts categorical distribution over $K \in \{0, \dots, \min(K_{\max}, |\mathcal{N}_{\text{cand}}|)\}$ and samples $K_i^t$ recipients sequentially without replacement, storing exact conditional log-probabilities $\sum_{m=1}^{K_i^t} \log P(r_m \mid r_{<m})$ for PPO updates.
- **No Information Leakage:** Hidden channel Markov states and future drop outcomes are never passed to the actor.

### Component 4: Stochastic Communication Channel Simulator (`link_model.py`, `scheduler.py`, `channel.py`)
- **Synthetic Abstraction Note:** This is a configurable discrete-time synthetic channel model, not a validated IEEE 802.11 / 5G RF propagation simulator.
- Models directed per-link `(sender, receiver)` reachability, independent Bernoulli drops, two-state Gilbert-Elliott Markov burst outages ($G \leftrightarrow B$), fixed/stochastic latency in ms mapped to steps, finite packet queues (`queue_capacity_packets`), per-step byte bandwidth caps (`bandwidth_bytes_per_step`), TTL expiration (`message_ttl_steps`), and sequence numbers for out-of-order rejection.
- **Attribution Rule:** Sender resource costs penalize **attempted** transmissions and attempted bytes:
  $$C_{\text{comm}}(t) = \lambda_{\text{msg}} N_{\text{attempted}}(t) + \lambda_{\text{byte}} B_{\text{attempted}}(t)$$
  Exogenous channel drops, queue drops, and delays are environment transitions and are **never** included in PPO policy log-probabilities or treated as sender-chosen non-transmissions.

### Component 5: AoI-Aware Message Cache & Stale-State Estimation (`message_cache.py`, `stale_state_estimator.py`)
- Receiver $i$ stores the freshest accepted packet per sender $j$ (enforcing `gen_step` and `seq_num` monotonicity).
- **Source-Timestamp AoI:** $\Delta_{ij}(t) = t - u_{ij}(t)$, distinct from delivery latency.
- **Constant-Velocity Stale-State Prediction & Uncertainty:** Within `cache_max_age_steps`:
  $$\hat{p}_j(t) = p_j(u_{ij}) + v_j(u_{ij}) \cdot \Delta_{ij}(t), \qquad \Sigma_{ij}(t) = \text{clip}(\Sigma_0 + Q \cdot \Delta_{ij}(t), 0, 1)$$
- Soft freshness- and uncertainty-weighted message aggregation is fused with summary AoI, uncertainty, cache validity, and mean causal reliability for the movement actor.

---

## 3. Baseline Adaptations & Limitations

- **IPPO / MAPPO / Dense MAPPO:** Use the exact same continuous `ContinuousActor`, observation vector, and `WarehouseEnv` interface.
- **IC3Net-Style MAPPO:** Adapts IC3Net's learned binary gate to continuous-control CTDE (`Broadcast` aggregation over our directed channel when `gate=1`). Not an exact LSTM-hidden-state reproduction of the original discrete/GridWorld paper.
- **TarMAC-Style MAPPO:** Adapts TarMAC's targeted communication to decentralized sender-side causal scoring (fixed Top-1) without leaking receiver step-$t$ hidden features before arrival.
- **TGN-APC-Style MAPPO:** Adapts per-neighbor cached message reuse with AoI weighting (Zhang et al., 2026) into our continuous collision-sensitive warehouse.
- **MA-DyRoLT-Style MAPPO:** Adapts GRU temporal encoding + risk estimation + sparse Top-2 routing (Liang et al., 2026) without pedestrian-dataset trajectory pretraining.
- **QMIX:** Retained solely as a legacy discrete-action reference (`backend/app/rl/algorithms/qmix.py`); not directly comparable to continuous 2D control.
