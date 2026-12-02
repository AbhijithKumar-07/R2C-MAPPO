# Reference Repositories and Data Sources Evaluation

This document provides a comprehensive evaluation of reference repositories and supporting data sources studied for the **Communication-Efficient Multi-Agent Reinforcement Learning (MARL) for Cooperative Decision-Making in Dynamic Environments** project.

---

## 1. Primary Reference: Kivski Tactical AI Simulator

| Attribute | Details |
| :--- | :--- |
| **Repository** | `GeFAA/kivski-tactical-ai-simulator` (https://github.com/GeFAA/kivski-tactical-ai-simulator) |
| **Technology Stack** | React, TypeScript, PixiJS, FastAPI, WebSockets, PettingZoo, PyTorch, Recurrent MAPPO, TarMAC |
| **License** | **MIT License** (Permissive; allows modification, distribution, and adaptation with attribution) |
| **Relevant Directories** | - `apps/web`: React/PixiJS frontend, Canvas viewport, communication line overlays, WebSocket live client.<br>- `apps/api`: FastAPI backend, WebSocket state broadcaster, event serialization.<br>- `packages/sim`: Simulation state representation and coordinate mapping.<br>- `packages/agents`: Recurrent MAPPO, TarMAC attention mechanism, learnable communication gate.<br>- `docs/ARCHITECTURE.md`, `docs/ML.md`, `docs/OBSERVATION_ACTION_SPEC.md`: Architectural blueprints and observation contracts. |
| **Components to Reuse / Adapt** | - **PixiJS Rendering Pipeline**: Viewport scaling, agent sprite circles, dynamic vector overlays for agent-to-agent communication links, and obstacle rendering.<br>- **WebSocket State Synchronization Protocol**: Low-latency binary/JSON streaming pattern for simulation frames.<br>- **TarMAC-style Attention Concept**: Learned key-query matching between sender message embeddings and receiver states.<br>- **Metrics Broadcaster Pattern**: Decoupled async broadcasting thread that pushes metrics to clients without blocking training rollouts. |
| **Components to Implement Independently** | - **Cooperative 2D Environment**: Kivski implements a 5v5 bomb-defuse competitive tactical shooter. We must implement our own cooperative multi-agent dynamic navigation, obstacle negotiation, and target collection environment.<br>- **Communication-Aware MAPPO Architecture**: Adaptive learned communication gating conditioned on local observation change ($\Delta o_i^t$) and coordination indicators ($q_i^t$), with explicit communication cost penalty ($\lambda_{msg}, \lambda_{byte}$) in the actor-critic loss.<br>- **Selective Recipient Mechanism**: Top-$k$ and relevance-threshold routing to minimize unneeded transmissions.<br>- **Full-Stack Experiment Tracker**: Native PostgreSQL experiment persistence, comparative analytics, and checkpoint management. |
| **Integration Notes** | Adopt the clean separation between simulation state calculation and rendering. Use PixiJS container layers (Floor -> Obstacles -> Targets -> Communication Lines -> Agents -> HUD Overlays). Preserve MIT license attribution in adapted rendering utilities. |

---

## 2. Dashboard Reference: ML Experiment Tracker

| Attribute | Details |
| :--- | :--- |
| **Repository** | `Harkiran11/ml-experiment-tracker` (https://github.com/Harkiran11/ml-experiment-tracker) |
| **Technology Stack** | React, Flask, PostgreSQL, Redis, Docker, Recharts |
| **License** | **MIT License** |
| **Relevant Directories** | - `frontend/src/components`: Experiment list table, metric detail panels, comparison views.<br>- `backend/app/models`: Relational experiment schemas (Run, Metric, Parameter, Artifact). |
| **Components to Reuse / Adapt** | - **Experiment Comparison UI Layout**: Multi-run parameter side-by-side comparison tables.<br>- **Recharts Multi-Metric Overlays**: Plotting multiple runs on the same coordinate axes with color-coded legends and confidence bands.<br>- **Metric Filtering & Sorting**: Filtering runs by status, algorithm, date, and performance threshold. |
| **Components to Implement Independently** | - Adapt Flask + React stack to our modern **Next.js (App Router, TypeScript) + FastAPI (Pydantic v2, SQLAlchemy 2.0)** stack.<br>- Add MARL-specific metrics: communication overhead, message reduction percentage, collision rate, and team return. |
| **Integration Notes** | Do not copy Flask backend. Re-implement relational models cleanly in SQLAlchemy with PostgreSQL support and SQLite fallback for portable local testing. |

---

## 3. Workflow Reference: AutoRL X

| Attribute | Details |
| :--- | :--- |
| **Repository** | `lorifranke/autorlx` (https://github.com/lorifranke/autorlx) |
| **Technology Stack** | Interactive RL platform (Python backend, interactive web UI) |
| **License** | **GNU General Public License v3.0 (GPL-3.0)** |
| **Relevant Directories** | Training configuration builders, experiment life-cycle management, hyperparameter tuning modules. |
| **Components to Reuse** | **None (Code Reuse Strictly Prohibited due to GPL-3.0 Copyleft)**. |
| **Components to Implement Independently** | - Independent implementation of the training configuration panel (algorithm selection, environment hyperparameters, learning rates, communication penalties, random seed inputs).<br>- Independent asynchronous background training worker pool using Python `asyncio` and `concurrent.futures`. |
| **Integration Notes** | Only study the user experience workflow (Configure -> Launch -> Stream Live -> Checkpoint -> Compare). Absolutely no source code, templates, or snippets may be copied from AutoRL X to preserve project license independence. |

---

## 4. Real-Time Streaming Reference: TrainDash

| Attribute | Details |
| :--- | :--- |
| **Repository** | `Glicmack/traindash` / `tomberch/training-dash` |
| **Technology Stack** | Python, React, WebSockets, Docker |
| **License** | AGPL-3.0 / Open Source reference |
| **Relevant Directories** | Real-time metric streaming pipelines, WebSocket telemetry handlers. |
| **Components to Reuse / Adapt** | Architectural concept of non-blocking real-time metric emitting queues (`asyncio.Queue`) separating the simulation/training loop from WebSocket push broadcasts. |
| **Components to Implement Independently** | Complete WebSocket server and client implementation using FastAPI WebSockets and Zustand store in Next.js. Custom schemas for MARL telemetry (step, actor_loss, critic_loss, comm_overhead, team_return, gate_prob). |
| **Integration Notes** | Ensure high-frequency simulation frames (10–30 Hz) are throttled or decoupled from slower metric aggregation streams (1 Hz) to prevent frontend UI lag. |

---

## 5. Experiment Tracking Reference: Aim Experiment Tracker

| Attribute | Details |
| :--- | :--- |
| **Repository** | `aimhubio/aim` (https://github.com/aimhubio/aim) |
| **Technology Stack** | Python, C++ RocksDB storage engine, React, Apache License 2.0 |
| **License** | **Apache License 2.0** |
| **Relevant Directories** | Metric storage engine, SDK logging API, experiment run grouping. |
| **Components to Reuse / Adapt** | Logging API design: `tracker.track(value, name="comm_loss", step=step, context={"epoch": epoch})`. Run tagging and metadata organization principles. |
| **Components to Implement Independently** | Full native tracking layer: Aim's binary RocksDB engine introduces heavy platform dependencies. We will use a lightweight, robust SQL (PostgreSQL/SQLite) + JSONL + CSV experiment logging system that directly integrates with FastAPI and Next.js without requiring external server processes. |
| **Integration Notes** | Provide standard CSV/JSON export and optional TensorBoard summary writers (`torch.utils.tensorboard.SummaryWriter`) for maximum reproducibility across academic environments. |

---

## 6. Multi-Agent RL Standards: PettingZoo & MPE2

| Attribute | Details |
| :--- | :--- |
| **Repository** | `Farama-Foundation/PettingZoo` (https://github.com/Farama-Foundation/PettingZoo) & `Farama-Foundation/MPE2` (https://mpe2.farama.org/) |
| **Technology Stack** | Python, Gymnasium, PettingZoo `ParallelEnv` / `AECEnv` |
| **License** | **MIT License** |
| **Relevant Scenarios** | `simple_spread_v3`, `simple_world_comm_v3`, `simple_reference_v3` |
| **Components to Reuse / Adapt** | Standard `ParallelEnv` API conventions (`reset(seed)`, `step(actions)` returning `{agent_id: (obs, reward, term, trunc, info)}`). Standard observation and action space representations. |
| **Components to Implement Independently** | Environment wrappers that extract global states for centralized critics, calculate dynamic observation differentials ($\Delta o_i^t$), inject communication delay/packet loss for channel robustness testing, and track communication bytes/messages. |
| **Integration Notes** | Use the `ParallelEnv` interface as the standard adapter interface for all algorithms so our custom cooperative environment, MPE2 scenarios, and Level-Based Foraging (LBF) share an identical API. |

---

## 7. Supporting Kaggle Datasets Evaluation

| Dataset | Provenance & URL | Columns & Modality | License & Constraints | Proposed Integration in MARL Framework |
| :--- | :--- | :--- | :--- | :--- |
| **StarCraft II Player Prediction Challenge** | INSA / Kaggle (`the-insa-starcraft-2-player-prediction-challenge`) | Replay action logs, timestamps, player actions (APM, hotkeys, unit commands, resource spending) | Competition terms (Research & Educational use) | Used as empirical prior for multi-agent action sequences, coordination burstiness, and temporal decision frequency. Preprocessed to model agent decision delays. |
| **Traffic Prediction Dataset** | fedesoriano / Kaggle (`traffic-prediction-dataset`) | `DateTime`, `Junction` (1–4), `Vehicles`, `ID` (48,120 hourly time-series records) | Open Database License (ODbL) / CC BY 4.0 | Normalized traffic density curves used to drive dynamic obstacle spawning rates and congestion dynamics in the 2D cooperative simulation environment. |
| **Green Energy-Efficient VANET Routing Dataset** | zara2099 / Kaggle (5G-VANET Energy-Efficient Routing) | Packet delivery ratio, network latency, energy consumption, signal-to-noise ratio, hops | Creative Commons Attribution 4.0 | Used to parameterize empirical communication cost ($\lambda_{byte}$, transmission energy) and simulate realistic packet drop / network latency under constrained channels. |

> **Important Distinction**: These Kaggle datasets serve as supporting dynamic profiles and channel parameterizations; they do **not** replace the interactive reinforcement learning loop. Trajectories are generated dynamically via PettingZoo/MPE2 and our custom cooperative environment.

