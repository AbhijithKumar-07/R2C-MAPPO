# Multi-Agent Reinforcement Learning Benchmark Suite

This document outlines the benchmark environments utilized to evaluate the **Communication-Aware MAPPO** architecture against established baselines.

---

## 1. Multi-Agent Particle Environments 2 (MPE2) — Primary Benchmark

- **Source**: `Farama-Foundation/MPE2` (https://mpe2.farama.org/) / `PettingZoo`
- **License**: MIT License
- **Environment Class**: Continuous 2D particle dynamics with discrete navigation actions.

### Selected Scenarios:

#### A. Simple Spread (`simple_spread_v3`)
- **Agents**: $N = 3$ (expandable to $N = 5, 8$)
- **Landmarks**: $K = N$
- **Objective**: Agents must cooperatively cover all landmarks while avoiding mutual collisions.
- **Observation**:
  - Velocity: $v_i \in \mathbb{R}^2$
  - Own Position: $p_i \in \mathbb{R}^2$
  - Relative Landmark Positions: $p_k - p_i \in \mathbb{R}^2 \times K$
  - Relative Teammate Positions: $p_j - p_i \in \mathbb{R}^2 \times (N-1)$
  - Received Communication: $c_i \in \mathbb{R}^{d_m}$
- **Action Space**: Discrete(5) $\rightarrow$ [No-op, Move Left, Move Right, Move Down, Move Up]
- **Shared Team Reward**:
  $$R_t = - \sum_{k=1}^K \min_{i} \|p_i - l_k\|_2 - \sum_{i \neq j} \mathbf{1}_{\{\|p_i - p_j\| < 2r\}} \cdot c_{col}$$
- **Role in Research**: Primary benchmark for validating learned communication gating, measuring whether agents communicate only when landmark ownership contention arises.

#### B. Simple World Comm (`simple_world_comm_v3`)
- **Agents**: Good agents (cooperative), Adversaries (competitive/pursuit), Food targets, Forests (occlusion).
- **Role in Research**: Assesses communication under partial observability and occlusion (forests shield agents from visual observation, making inter-agent communication essential).

---

## 2. Level-Based Foraging (LBF) — Secondary Benchmark

- **Source**: `HRI-EU/lb-foraging` (https://github.com/HRI-EU/lb-foraging)
- **License**: MIT License
- **Environment Class**: Discrete grid-world ($8 \times 8$, $10 \times 10$) with level-constrained cooperative foraging.

### Dynamics & Coordination Challenge:
- Each agent has an assigned capability level $L_i \in \{1, 2, 3\}$.
- Food items are scattered on the grid with required collection levels $L_f \in \{1, \dots, \sum L_i\}$.
- A food item is collected **if and only if** the sum of levels of agents simultaneously loading it is $\ge L_f$:
  $$\sum_{i \in \mathcal{A}_{\text{loading}}} L_i \ge L_f$$
- **Role in Research**: Tests selective message delivery. If an agent discovers a high-level food item ($L_f = 4$), it must selectively alert only the teammate with sufficient level to co-load, rather than broadcasting to low-level agents who cannot assist.

---

## 3. StarCraft Multi-Agent Challenge v2 (SMACv2) — Advanced Benchmark

- **Source**: `oxwhirl/smacv2` (https://github.com/oxwhirl/smacv2)
- **License**: Apache License 2.0
- **Environment Class**: Procedurally generated multi-unit micro-management battles in StarCraft II.
- **Role in Research**: Evaluates generalization under procedurally generated unit distributions, asymmetric unit types (Terran, Protoss, Zerg), and dynamic line-of-sight constraints.

---

## 4. Benchmark API Standard: PettingZoo `ParallelEnv`

All environments (custom 2D cooperative world, MPE2, and LBF) are wrapped to conform to PettingZoo's `ParallelEnv`:

```python
class ParallelEnv:
    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        ...
    def step(self, actions: dict[str, Any]) -> tuple[
        dict[str, np.ndarray],  # observations
        dict[str, float],       # rewards
        dict[str, bool],        # terminations
        dict[str, bool],        # truncations
        dict[str, dict]         # infos (comm stats, collisions)
    ]:
        ...
```
This strict interface contract allows algorithms (`RandomPolicy`, `IPPO`, `MAPPO`, `CommMAPPO`, `QMIX`) to run interchangeably across any benchmark without code changes.

