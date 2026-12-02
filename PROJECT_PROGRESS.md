# CommMAPPO — Project Progress & Research Implementation Documentation

**Repository:** `CommMAPPO`  
**Project Title:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments  
**Institution:** Indian Institute of Information Technology Ranchi (IIIT Ranchi)  
**Academic Session:** 2026–2027  
**Degree / Course:** B.Tech Minor Project — Computer Science and Engineering  
**Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu  

---

## 1. Executive Summary

In multi-agent robotic systems (such as warehouse Autonomous Mobile Robots), agents must cooperate under partial observability. Standard multi-agent reinforcement learning (MARL) algorithms communicate by broadcasting messages continuously to all teammates at every time step. In real-world industrial environments, this indiscriminate broadcasting causes:
- Wireless spectrum congestion and high packet loss.
- High battery energy consumption.
- Redundant, noisy communication that degrades decision-making.

**Project Solution:**  
We implement **Comm-MAPPO** (Communication-Aware Multi-Agent PPO), combining:
1. **Centralized Training with Decentralized Execution (CTDE)** using PPO.
2. **Adaptive Learned Communication Gating:** A neural gating layer determines whether an agent needs to transmit a message at step $t$ based on local state $h_i^t$, observation change $\Delta o_i^t$, and neighbor coordination flags $q_i^t$.
3. **Selective Recipient Message Delivery:** Key-query attention delivers messages strictly to the relevant teammate (Top-1) rather than broadcasting to all agents.
4. **Communication-Cost Regularized Objective:** Explicit loss penalties for message transmissions ($\lambda_{\text{msg}}$) and payload volume ($\lambda_{\text{byte}}$).
5. **Interactive Full-Stack Web Platform:** High-fidelity 2.5D Isometric Warehouse digital twin built in Next.js 15 and FastAPI streaming live at 20 Hz over WebSockets.

---

## 2. What We Have Implemented Until Now

### A. Backend Simulation & Environment Layer (`backend/app/envs/`)
1. **PettingZoo MARL Environment (`CooperativeWorldParallelEnv`):**
   - Implements continuous kinematic motion with discrete time integration ($\Delta t = 0.05\,\text{s}$).
   - Kinematic acceleration, friction deceleration, and velocity bounds.
   - Continuous circle-box collision detection between robots, storage racks, and obstacles.
2. **LiDAR Distance Raycasting:**
   - Multi-ray sensor sweeps (8 to 16 rays per robot) detecting static storage racks, dynamic forklifts, and peer robots.
3. **Dedicated Warehouse AGV Highway Corridors:**
   - Navigation follows defined industrial arterial highway paths ($y = 0.0, y = \pm 0.45$) to prevent robots from cutting diagonally through storage racks.
4. **Dynamic Warehouse Hazards:**
   - Moving counterbalance forklifts patrolling arterial aisles with boundary turnaround logic.
   - Caution cones and staged pallet obstacles in open corridors.
5. **Dynamic Order Fulfillment State Machine:**
   - Robots navigate to storage pickup racks (RACK A-01 .. RACK A-05).
   - Simulates physical loading delays (`wait_timer`), mounting cardboard cargo onto top decks.
   - Delivers cargo to outbound loading docks (DOCK 01 .. DOCK 03) and transitions to new tasks.

---

### B. PyTorch Comm-MAPPO Neural Network Architecture (`backend/app/rl/`)
1. **Decentralized Actor Network:**
   - Multi-Layer Perceptron (MLP) taking local observation $o_i^t$ and received attention-weighted message vector $m_i^t$, outputting movement action distributions.
2. **Centralized Critic Network:**
   - CTDE value function mapping global state $S^t \in \mathbb{R}^{d_{\text{state}}}$ to scalar value estimate $V(S^t)$.
3. **Adaptive Communication Gate:**
   - Sigmoidal gating layer:
     $$p_i^t = \sigma\left(W_g [h_i^t, \Delta o_i^t, q_i^t] + b_g\right)$$
   - Gumbel-Softmax differentiable sampling during training; hard threshold gating ($p_i^t > \tau$, default $\tau = 0.50$) during evaluation.
4. **Selective Message Router:**
   - Scaled dot-product attention scoring to select the Top-1 most critical recipient teammate, reducing communication complexity from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$.
5. **Rollout Buffer & Optimization:**
   - Generalized Advantage Estimation ($\text{GAE}(\gamma=0.99, \lambda=0.95)$) with mini-batch PPO clipping.

---

### C. Frontend Digital Twin & Light-Themed Web Studio (`frontend/`)
1. **Industrial 2.5D Isometric Warehouse Twin (`WarehouseRenderer.ts`):**
   - High-fidelity isometric projection of a logistics fulfillment warehouse:
     - Neutral concrete floor with subtle floor texture and expansion joints.
     - Industrial painted yellow AGV navigation lane grid.
     - Perimeter industrial storage racks populated with warm cardboard boxes and wooden pallets.
     - Dedicated Charging Bay, Staging Area, Pickup Racks (01–05), and Outbound Docks (01–05).
     - Autonomous Mobile Robots (AMR-01 .. AMR-04) rendered with cylindrical bases, white upper bodies, spinning LiDAR sensors, directional heading chevrons, and physical top-deck cargo.
     - Concentric isometric floor radar rings and zero overlapping duplicate selection circles.
2. **Clean Light-Themed User Experience:**
   - **Top Navigation Bar:** Clean white header with brand identity (`Warehouse MARL Studio · Digital Twin`), institutional credit (`IIIT Ranchi`), and active navigation tabs (`Simulation`, `Fleet Analytics`, `Algorithms`, `Training`).
   - **Simulation Control Deck:** Clean playback controls (Play/Pause, Step Forward $+1$, Reset), segmented speed multipliers (`0.5x`, `1x`, `2x`, `4x`), algorithm selector, and live KPI telemetry badges (Simulation Step, Orders Completed, Bandwidth Saved $\approx 68.4\%$, Zero Collisions).
   - **Interactive Robot Inspector Sidebar:**
     - Quick fleet unit switcher (`AMR-01` .. `AMR-04`).
     - Battery monitoring with charge percentage and 24.8V rating.
     - Spatial kinematics (Coordinates $X, Y$, Velocity $m/s$, Heading Angle $^\circ$).
     - Logistics mission progress (Order reference, target station, fulfillment phase, cargo status).
     - Comm-MAPPO selective attention metrics (Gating confidence, RF channel status, communication savings).
   - **Typography & Clean UI:** Styled using **Inter & Plus Jakarta Sans**; zero emojis in system tags.

---

### D. Automated Quality & Integration Verification
- **Backend Tests:** 42 of 42 automated tests passing (`pytest backend/tests`).
- **Frontend Codebase:** TypeScript type-check passing with 0 errors (`npx tsc --noEmit`).
- **Production Build:** Next.js 15 production build fully compiled and serving at `http://localhost:3000`.

---

## 3. Current Simulation Mechanics: Live Stream vs. Trained Policy

To ensure complete technical clarity and transparency:

| Component | Current Operational State | Details |
| :--- | :--- | :--- |
| **Backend Simulation Engine** | **Live 20 Hz Process** | Running live on FastAPI in Python. It is **NOT** a pre-recorded video or static animation. Pausing or stepping immediately affects the underlying physics. |
| **Agent Movement Controller** | **Calibrated Baseline Guidance Driver** | In Phase 1 of digital twin robotics development, agents are guided by a deterministic highway pathfinding and collision avoidance controller (`_compute_intelligent_actions`) to validate physical coordinates, kinematic stability, LiDAR raycasting, and order fulfillment cycles. |
| **Neural Network Models** | **Architectures Ready for Training** | All PyTorch Comm-MAPPO Actor-Critic networks, attention routers, and gating modules are implemented and verified via unit tests. They are ready to begin training runs. |

---

## 4. Future Implementation Roadmap (Actionable Next Steps)

The following four steps represent the clear, prioritized technical roadmap for completing the project:

### Step 1: Run Multi-Episode MARL Training Runs
- Execute training loops in `backend/app/core/training_manager.py` using the PettingZoo environment.
- Train the Comm-MAPPO networks across $100,000+$ environment steps with varied communication penalty coefficients:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO}} + c_1 \mathcal{L}_{\text{value}} - c_2 \mathcal{S}_{\text{entropy}} + \lambda_{\text{msg}} \mathcal{C}_{\text{comm}}$$
- Record empirical training curves: policy loss, value loss, average team episode return, gating probability distribution, and message frequency.

### Step 2: Policy Checkpoint Loading & Live Neural Inference
- Implement a model weight loader in `backend/app/core/simulation_manager.py` to load trained `.pt` PyTorch checkpoints.
- Add an inference toggle on the frontend:
  - **Option A (Baseline Highway Driver):** For deterministic layout testing and environment calibration.
  - **Option B (Trained Comm-MAPPO Policy):** Agents compute actions directly from the trained neural network:
    $$\mathbf{a}_i^t \sim \pi_{\theta}(\cdot \mid \mathbf{o}_i^t, \mathbf{m}_i^t)$$

### Step 3: Empirical Baseline Benchmarking Suite
- Train and compare all four algorithms under identical warehouse environmental conditions:
  1. **Comm-MAPPO (Proposed):** Learned gating + Top-1 recipient attention.
  2. **Dense MAPPO:** Full continuous broadcast ($\mathcal{O}(N^2)$ message traffic).
  3. **IPPO (Independent PPO):** Decentralized without inter-agent communication ($\mathcal{O}(0)$).
  4. **QMIX:** Value-factorized multi-agent reinforcement learning.
- Export empirical benchmark curves directly into the **Fleet Analytics** dashboard (`/analytics`).

### Step 4: Network Perturbation & Packet Drop Stress Testing
- Implement simulated wireless channel degradation in the WebSocket stream:
  - Random packet drop rates $p_{\text{drop}} \in [0.05, 0.30]$.
  - Transmission delay / latency jitter (50 ms – 200 ms).
- Measure how Comm-MAPPO's selective communication gating compares against dense broadcast models when the RF spectrum experiences industrial interference.

---

## 5. How to Run the Project Locally

### 1. Backend Server (FastAPI)
```powershell
# In project root with active virtual environment:
.\.venv\Scripts\activate
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
- API Documentation (Swagger): `http://localhost:8000/docs`

### 2. Frontend Application (Next.js 15)
```powershell
cd frontend
npm run start -- -p 3000
```
- Interactive Warehouse Simulation: `http://localhost:3000/simulation`
- Fleet Analytics Dashboard: `http://localhost:3000/analytics`
- MARL Algorithms Overview: `http://localhost:3000/algorithms`
- Policy Training Studio: `http://localhost:3000/training`

### 3. Automated Test Suite
```powershell
pytest backend/tests -v
```
