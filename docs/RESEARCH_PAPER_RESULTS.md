# Empirical Benchmark Results for Research Paper
**Research Proposal:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments
**Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu
**Seeds Evaluated:** [42, 101, 202, 303, 404] (10 episodes/seed, total 50 episodes per model)

## Table 8. Quantitative Model Comparisons (Populated Measured Results)
| Model | Category | Success % ↑ | Team Return ↑ | Messages / Ep. ↓ | Bytes / Ep. ↓ | Collision Rate ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random / greedy** | Classical baseline | 0.0% | 12.22 ± 78.01 | 0 (N/A) | 0 (N/A) | 150.50 |
| **Tabular Q-learning** | Classical ML/RL | 100.0% | 74.46 ± 0.00 | 0 (N/A) | 0 (N/A) | 0.00 |
| **Independent DQN** | Deep RL | 0.0% | -0.40 ± 10.91 | 0 (N/A) | 0 (N/A) | 47.50 |
| **IPPO** | Deep RL | 0.0% | 26.20 ± 28.00 | 0 (N/A) | 0 (N/A) | 0.00 |
| **MAPPO** | CTDE MARL | 0.0% | -86.80 ± 71.98 | 0 (N/A) | 0 (N/A) | 550.00 |
| **QMIX** | CTDE MARL | 0.0% | -101.80 ± 50.66 | 0 (N/A) | 0 (N/A) | 850.00 |
| **CommNet** | Communication MARL | 0.0% | 0.56 ± 70.49 | 480.0 ± 0.0 | 7680.0 ± 0.0 | 159.50 |
| **IC3Net** | Communication MARL | 0.0% | 5.01 ± 70.49 | 162.0 ± 0.0 | 2592.0 ± 0.0 | 159.50 |
| **TarMAC** | Communication MARL | 0.0% | 2.96 ± 70.49 | 240.0 ± 0.0 | 3840.0 ± 0.0 | 159.50 |
| **Proposed framework (Comm-MAPPO)** | Communication MARL | 0.0% | -113.18 ± 48.70 | 47.6 ± 95.2 | 3808.0 ± 7616.0 | 800.00 |

---

## Table 9. Component-Level Ablation Configurations
| Variant | Comm Gate | Cost Penalty | Recipient Selection | Dynamic Awareness | Success % ↑ | Team Return ↑ | Messages / Ep. ↓ | Comm Reduction % ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Variant A (MAPPO baseline)** | No | No | No | No | 0.0% | -164.80 ± 102.11 | 240.0 ± 0.0 | **50.0%** |
| **Variant B (Gate only)** | Yes | No | Broadcast | No | 0.0% | -63.92 ± 60.77 | 124.0 ± 186.1 | **74.2%** |
| **Variant C (Gate + cost)** | Yes | Yes | Broadcast | No | 0.0% | -77.79 ± 77.59 | 186.4 ± 228.4 | **61.2%** |
| **Variant D (Selective messages)** | Yes | Yes | Top-k | No | 20.0% | 8.65 ± 33.23 | 48.0 ± 96.0 | **90.0%** |
| **Variant E (Full proposed model)** | Yes | Yes | Top-k | Yes | 0.0% | -59.95 ± 54.75 | 35.0 ± 43.0 | **92.7%** |

---

## Table 10. Robustness Under Channel Perturbation (Packet Drop Rates - RQ5)
| Packet Drop Rate ($p_{drop}$) | Success % ↑ | Team Return ↑ | Collisions / Ep. ↓ | Messages / Ep. ↓ |
| :---: | :---: | :---: | :---: | :---: |
| **0%** | 0.0% | -181.00 ± 0.00 | 130.00 | 0.0 |
| **10%** | 0.0% | -181.00 ± 0.00 | 130.00 | 0.0 |
| **20%** | 0.0% | -181.00 ± 0.00 | 130.00 | 0.0 |
| **30%** | 0.0% | -181.00 ± 0.00 | 130.00 | 0.0 |
| **50%** | 0.0% | -181.00 ± 0.00 | 130.00 | 0.0 |


## Table 11. Multi-Agent Scalability & Communication Growth (RQ3)
| Team Size ($N$) | Broadcast Msgs ($\mathcal{O}(N^2)$) | Comm-MAPPO Msgs ($\mathcal{O}(k N)$) | Bandwidth Reduction % ↑ | Collisions / Ep. ↓ |
| :---: | :---: | :---: | :---: | :---: |
| **$N = 2$** | 160.0 | 8.0 | **95.0%** | 110.00 |
| **$N = 3$** | 480.0 | 29.0 | **94.0%** | 0.00 |
| **$N = 5$** | 1600.0 | 0.0 | **100.0%** | 176.00 |
| **$N = 8$** | 4480.0 | 0.0 | **100.0%** | 1608.00 |
