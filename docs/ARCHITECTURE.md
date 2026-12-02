# System Architecture & Technical Specification

## Project Title
**Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments**

---

## 1. High-Level Architecture Overview

The system is structured as a decoupled, multi-layer full-stack research platform consisting of a high-performance **FastAPI (Python 3.12)** backend powering reinforcement learning workers and physics simulation, paired with an interactive **Next.js (React 19, TypeScript, PixiJS, Tailwind CSS)** frontend.

```
+-------------------------------------------------------------------------+
|                         Next.js 15+ Frontend                            |
|  - Dashboard (Overview, KPIs, Activity Feed)                            |
|  - Simulation Visualizer (PixiJS 2D Canvas, Vectors, HUD, Playback)     |
|  - Training Studio (Hyperparameter Config, Live Streaming Loss/Return)  |
|  - Communication Inspector (Gate Probabilities, Top-k Links, Payloads)  |
|  - Experiment Analytics (Recharts Curves, Ablation Tables, CSV Export)  |
+--------------------+-------------------------------+--------------------+
                     | HTTP / REST                   | WebSockets
                     | (JSON Endpoints)              | (Binary/JSON Telemetry)
+--------------------v-------------------------------v--------------------+
|                         FastAPI Backend                                 |
|  - API Router (/api/training, /api/simulation, /api/experiments, etc.)  |
|  - WebSocket Broadcaster (/ws/simulation, /ws/training)                 |
|  - Asynchronous Background Worker Pool (Training / Rollout Management)  |
|  - SQLAlchemy 2.0 ORM with PostgreSQL / SQLite Database Engine          |
+--------------------+-------------------------------+--------------------+
                     |                               |
        +------------v------------+     +------------v------------+
        |   Simulation Manager    |     |    Training Manager     |
        | - 2D Physics World      |     | - PPO Policy Gradient   |
        | - Agent State Machine   |     | - Rollout Buffer        |
        | - Obstacles & Targets   |     | - Checkpoint Saver      |
        | - PettingZoo / MPE2     |     | - Multi-seed Evaluator  |
        +------------+------------+     +------------+------------+
                     |                               |
                     +---------------+---------------+
                                     |
+------------------------------------v------------------------------------+
|                Communication Intelligence Subsystem                     |
|  - Message Encoder (Linear / MLP Feature Projection)                    |
|  - Adaptive Communication Gate (Sigmoid + Bernoulli, Δo_t, q_t)         |
|  - Selective Router (Attention-based Key/Query Scoring, Top-k Limit)    |
|  - Communication Cost Regularizer (λ_msg, λ_byte Penalty in Loss)       |
|  - Channel Perturbation Module (Delay injection, Packet Drop)           |
|  - Communication Telemetry Logger (Attempted, Transmitted, Delivered)   |
+-------------------------------------------------------------------------+
```

---

## 2. Layer-by-Layer Architectural Breakdown

### Layer 1: Simulation Environment Layer
- **Custom Cooperative World (`CooperativeWorld2D`)**: Continuous 2D grid/planar space containing $N$ agents, $M$ stationary and dynamic obstacles, and $K$ cooperative targets.
- **Physics & Collisions**: Circle-circle and circle-AABB continuous collision detection.
- **Dynamic Perturbations**: Obstacle velocity shifts, dynamic obstacle spawning parameterized by traffic density curves, and target reassignment.
- **Benchmark Compatibility**: Standardized via PettingZoo `ParallelEnv` interface, supporting native benchmark environments (MPE2 `simple_spread_v3`, Level-Based Foraging `lb-foraging`).

### Layer 2: Agent Observation and Action Layer
- **Observation Space**: Local egocentric observation $o_i^t$ (own velocity, relative positions of nearest entities, local sensor rays).
- **Observation History & Differential**: Computation of $\Delta o_i^t = \|o_i^t - o_i^{t-1}\|_2$ representing sudden environmental shifts.
- **Coordination Feature Vector $q_i^t$**: Distance to closest teammate, collision warning flag, target contention indicator.
- **Action Space**: Discrete or continuous navigation actions $a_i^t \in \mathcal{A}_i$.

### Layer 3: Reinforcement Learning Layer
- **Centralized Training with Decentralized Execution (CTDE)**:
  - **Decentralized Actor $\pi_\theta(a_i^t \mid o_i^t, c_i^t)$**: Consumes only local observations and received messages.
  - **Centralized Critic $V_\phi(s^t)$**: Consumes global state $s^t = (o_1^t, \dots, o_N^t, \text{world\_state})$ strictly during training.
- **Core Algorithms**:
  1. `RandomPolicy`: Non-learning reference baseline.
  2. `IPPO`: Independent PPO without communication or centralized critic.
  3. `MAPPO`: Standard Multi-Agent PPO with centralized critic.
  4. `CommunicationAwareMAPPO`: Proposed architecture incorporating learned gating, cost penalties, and selective delivery.
  5. `QMIX`: Monotonic value-decomposition baseline for discrete cooperative tasks.

### Layer 4: Communication Intelligence Layer
- **`MessageEncoder`**: Maps local state $h_i^t$ to compact message embedding $z_i^t \in \mathbb{R}^{d_m}$.
- **`CommunicationGate`**:
  $$p_i^t = \sigma(W_g [h_i^t, \Delta o_i^t, q_i^t] + b_g)$$
  Binary decision $g_i^t \sim \text{Bernoulli}(p_i^t)$ during training; threshold $p_i^t > \tau$ during evaluation.
- **`SelectiveRouter`**: Scaled dot-product attention between sender key $k_i = W_k z_i^t$ and receiver query $q_j = W_q h_j^t$. Transmits only to Top-$k$ candidates or agents above relevance threshold $\gamma_{rel}$.
- **`CommunicationCost`**: Augmented reward function:
  $$\tilde{r}^t = r_{\text{task}}^t - \alpha c_{\text{collision}}^t - \beta c_{\text{time}}^t - \lambda_{\text{msg}} n_{\text{msg}}^t - \lambda_{\text{byte}} b^t$$
- **`ChannelPerturbation`**: Configurable latency buffer (1–3 steps) and packet loss probability ($p_{\text{drop}} \in [0, 0.5]$).

### Layer 5: Training and Experimentation Layer
- Multi-seed training pipeline with reproducible random seed initialization (`torch.manual_seed`, `np.random.seed`).
- Generalized Advantage Estimation (GAE-$\lambda$) with value-loss clipping and entropy regularization.
- Automated evaluation intervals reporting Mean Team Return, Task Success Rate, Communication Overhead, Collision Rate, and Message Reduction Percentage.
- Safe model checkpointing (`.pt` weights + training state metadata).

### Layer 6: Backend API Layer
- **FastAPI** web framework with asynchronous route handlers.
- **Pydantic v2** schemas for strict request/response validation.
- Background worker management for long-running RL training runs, isolated from the HTTP request cycle.
- WebSocket streaming endpoints (`/ws/simulation`, `/ws/training`) broadcasting real-time frame packets.

### Layer 7: Frontend Visualization Layer
- **Next.js 15+** with TypeScript and Tailwind CSS.
- **PixiJS 8+** high-performance 2D WebGL/WebGPU simulation renderer with smooth interpolation and communication ray visualizers.
- **Zustand** reactive client stores for decoupled simulation and training states.
- **Recharts** interactive charting components for training loss, reward progression, and communication ablation curves.

### Layer 8: Evaluation and Analytics Layer
- Statistical aggregations across 5+ evaluation seeds (mean, standard deviation, 95% confidence intervals).
- Ablation suite measuring component contribution (No Comm, Gate Only, Gate + Cost, Full Selective).
- Exportable metrics in JSON and CSV formats for academic publication.

---

## 3. Database Schema Design (SQLAlchemy / PostgreSQL)

1. **`experiments`**: Experiment metadata (name, description, algorithm, benchmark environment, status, created_at, duration).
2. **`configurations`**: Hyperparameters (learning_rate, gamma, gae_lambda, clip_param, comm_cost_msg, comm_cost_byte, top_k, num_agents, max_episodes).
3. **`training_metrics`**: Time-series training telemetry (step, episode, actor_loss, critic_loss, entropy, mean_reward, comm_frequency).
4. **`evaluation_runs`**: Evaluation summary records (seed, success_rate, mean_return, total_messages, total_bytes, collision_rate, completion_time).
5. **`checkpoints`**: Model checkpoint metadata (step, file_path, best_reward, file_size).

