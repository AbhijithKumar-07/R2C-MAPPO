# CommMAPPO

**Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments**  
**Department of Computer Science and Engineering**  
**Indian Institute of Information Technology Ranchi (IIIT Ranchi)**  
**Academic Session:** 2026–2027  
**Authors:**
- Yandrapu Abhijith Kumar
- Korra Ramunaidu

---

## 1. Project Overview

In cooperative Multi-Agent Reinforcement Learning (MARL), Autonomous Mobile Robots (AMRs) must collaborate under partial observability. Standard communication architectures broadcast messages indiscriminately at every time step, incurring high wireless bandwidth overhead, energy waste, and packet collisions in real-world industrial environments.

This project implements **Comm-MAPPO** (Communication-Aware Multi-Agent PPO):
1. **Centralized Training with Decentralized Execution (CTDE)** using multi-agent actor-critic networks.
2. **Adaptive Learned Communication Gating**: Agents learn when to transmit based on local state $h_i^t$, observation change $\Delta o_i^t$, and neighbor coordination flags $q_i^t$.
3. **Selective Recipient Message Delivery**: Messages are routed via attention scoring to the most critical teammate (Top-1) rather than universal broadcast.
4. **Explicit Communication-Cost Optimization**: Direct loss penalties for message transmissions ($\lambda_{\text{msg}}$) and payload volume ($\lambda_{\text{byte}}$).
5. **Interactive Full-Stack Web Platform**: Built with FastAPI and a Next.js 15 2.5D Isometric Warehouse digital twin running live at 20 Hz over WebSockets.

---

## 2. System Architecture

```text
CommMAPPO/
├── backend/
│   ├── app/
│   │   ├── api/            # REST endpoints (training, simulation, experiments, metrics)
│   │   ├── core/           # Simulation loop, training manager, benchmark evaluator
│   │   ├── db/             # SQLAlchemy ORM models and database session
│   │   ├── envs/           # 2D Warehouse environment, LiDAR sensors, PettingZoo wrapper
│   │   ├── rl/             # IPPO, MAPPO, Comm-MAPPO, QMIX, and communication modules
│   │   ├── schemas/        # Pydantic validation schemas
│   │   └── ws/             # Real-time WebSocket connection manager (20 Hz broadcast)
│   ├── tests/              # Pytest test suite (42 unit & integration tests)
│   └── requirements.txt    # Python 3.12 dependencies
├── frontend/
│   ├── app/                # Next.js 15 App Router pages (/simulation, /analytics, /algorithms, /training)
│   ├── components/         # 2.5D Isometric Canvas, Robot Inspector, Light-themed UI widgets
│   ├── hooks/              # Custom React hooks (WebSockets, simulation state)
│   ├── store/              # Zustand state stores
│   └── package.json        # Frontend dependencies
├── scripts/                # Verification, environment check, and test scripts
└── PROJECT_PROGRESS.md     # Detailed phase-by-phase implementation documentation
```

---

## 3. What Has Been Implemented

1. **Warehouse Digital Twin & Physics Environment:**
   - Continuous 2D kinematics with acceleration, friction, and collision bounds.
   - Dedicated industrial AGV highway network ($y = 0.0, y = \pm 0.45$) preventing diagonal rack clipping.
   - Dynamic forklift patrol hazards, caution zones, and order fulfillment cycles (pickup racks, loading timers, top-deck cargo, delivery docks).
   - Multi-ray LiDAR distance sweeps per robot.
2. **PyTorch Comm-MAPPO Architecture:**
   - Decentralized MLP Actor, Centralized Value Critic, Learnable Binary Gating Layer, Attention Router, and GAE Rollout Buffer.
3. **Modern Light-Themed Web Studio (Next.js 15):**
   - Clean, pleasant light-themed interface with **Inter** typography.
   - 2.5D Isometric Canvas with concrete floor, yellow AGV lanes, multi-tier perimeter storage racks with cardboard boxes & wooden pallets, charging bay, and AMR models.
   - Real-time Robot Inspector with battery monitoring, spatial kinematics, order fulfillment status, and Comm-MAPPO selective gating metrics.
   - Clean playback controls (Play/Pause, Step Forward $+1$, Speed Multipliers `0.5x`–`4x`, Algorithm Selector).
4. **Testing & Quality Assurance:**
   - 42 of 42 automated tests passing (`pytest backend/tests`).
   - TypeScript compilation passing with 0 errors.

---

## 4. Current Simulation vs. Neural Policy Inference

- **Current Live Simulation:** Driven by a live 20 Hz asynchronous loop on the FastAPI backend streaming to the frontend via WebSockets. It uses an **Expert Highway & Collision-Avoidance Driver** to validate physical kinematics, LiDAR raycasts, and order cycles.
- **Trained Neural Policy:** The PyTorch Comm-MAPPO Actor-Critic neural networks are implemented and tested. Upon running training, checkpoint weights (`.pt`) replace the heuristic driver for live neural inference.

---

## 5. Future Implementation Roadmap

1. **Multi-Episode MARL Training Runs:** Train Comm-MAPPO policies across $100,000+$ environment steps with varied communication cost penalties ($\lambda_{\text{msg}}, \lambda_{\text{byte}}$).
2. **Policy Checkpoint Loading:** Load trained PyTorch `.pt` weights into the simulation manager for direct neural policy inference ($\mathbf{a}_i \sim \pi_{\theta}(\cdot \mid \mathbf{o}_i, \mathbf{m}_i)$).
3. **Empirical Benchmarking:** Train and benchmark Comm-MAPPO against Dense MAPPO, IPPO, and QMIX, displaying empirical reward and loss curves on the Fleet Analytics page.
4. **RF Channel Perturbation Testing:** Introduce synthetic packet drops ($p_{\text{drop}} \in [0.05, 0.30]$) and transmission latency to evaluate communication robustness.

---

## 6. Quick Start

### Backend (Python FastAPI)
```bash
# 1. Activate virtual environment
.\.venv\Scripts\activate

# 2. Start backend server
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
- Swagger API Docs: `http://localhost:8000/docs`

### Frontend (Next.js 15)
```bash
cd frontend
npm run start -- -p 3000
```
- Web Application: `http://localhost:3000/simulation`

### Running Automated Tests
```bash
pytest backend/tests -v
```
