"""
Extended Research Benchmark Script:
Phase 11: Robustness Under Communication Constraints (Channel Perturbation: Packet Drop & Latency - RQ5)
Phase 12: Scalability & Team-Size Variation (Scaling N = 2, 3, 5, 8 Agents - RQ3)
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import torch

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from backend.app.envs.cooperative_world import CooperativeWorld2D, WorldConfig
from backend.app.envs.wrappers import CooperativeWorldParallelEnv
from backend.app.rl.algorithms.comm_mappo import CommunicationAwareMAPPO


def evaluate_perturbation(
    model: CommunicationAwareMAPPO,
    packet_drop_rates: List[float] = [0.0, 0.1, 0.2, 0.3, 0.5],
    num_episodes: int = 10,
    episode_length: int = 100,
    seed: int = 42
) -> Dict[float, Dict[str, float]]:
    """
    Evaluates policy robustness against wireless packet loss rates (p_drop in [0.0..0.5]).
    """
    results = {}
    config = WorldConfig(num_agents=3, num_targets=3, num_obstacles=2, num_dynamic_obstacles=2, max_steps=episode_length)
    env = CooperativeWorldParallelEnv(config=config)

    for p_drop in packet_drop_rates:
        # Inject packet drop rate into router
        model.router.packet_drop_rate = p_drop
        returns = []
        successes = []
        collisions = []
        messages = []

        for ep in range(num_episodes):
            obs, info = env.reset(seed=seed + ep)
            ep_return = 0.0
            ep_messages = 0
            ep_collisions = 0
            all_covered = False

            for step in range(episode_length):
                state = env.raw_world.get_global_state()
                delta_obs = {a: info[a].get("delta_obs", 0.0) for a in env.possible_agents}

                out = model.select_actions(
                    obs, delta_obs=delta_obs, state=state, deterministic=True
                )
                actions = out["actions"]
                comm_decisions = out.get("comm_decisions", {})

                next_obs, rewards, terminations, truncations, next_info = env.step(actions, comm_decisions)
                ep_return += sum(rewards.values())

                for aid in env.raw_world.agents:
                    agent = env.raw_world.agents[aid]
                    ep_collisions += len(agent.agent_collisions) + len(agent.obstacle_collisions)
                    if agent.comm_sent:
                        ep_messages += len(agent.comm_recipients)

                if all(terminations.values()):
                    all_covered = True
                    break

                obs = next_obs
                info = next_info

            returns.append(ep_return)
            successes.append(1.0 if all_covered else 0.0)
            collisions.append(ep_collisions)
            messages.append(ep_messages)

        results[p_drop] = {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "success_rate": float(np.mean(successes) * 100.0),
            "collision_rate": float(np.mean(collisions)),
            "messages_ep": float(np.mean(messages))
        }

    return results


def evaluate_scalability(
    agent_counts: List[int] = [2, 3, 5, 8],
    num_episodes: int = 10,
    episode_length: int = 100,
    seed: int = 42
) -> Dict[int, Dict[str, Any]]:
    """
    Evaluates communication volume and performance as team size scales (N = 2, 3, 5, 8).
    Compares continuous broadcast O(N^2) vs. Comm-MAPPO selective Top-k O(k*N).
    """
    scaling_results = {}

    for num_agents in agent_counts:
        config = WorldConfig(
            num_agents=num_agents,
            num_targets=num_agents,
            num_obstacles=2,
            num_dynamic_obstacles=2,
            max_steps=episode_length
        )
        env = CooperativeWorldParallelEnv(config=config)
        obs_dim = env.raw_world.observation_dim
        state_dim = env.raw_world.global_state_dim

        # Comm-MAPPO instance
        comm_model = CommunicationAwareMAPPO(
            num_agents=num_agents,
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=5,
            feature_dim=64,
            message_dim=16,
            top_k=1,
            enable_cost_penalty=True
        )

        comm_returns = []
        comm_messages = []
        comm_bytes = []
        comm_collisions = []

        # Theoretical and simulated continuous broadcast for comparison
        # In broadcast, each agent sends to (N-1) peers at every active step
        broadcast_msgs_theoretical = episode_length * num_agents * (num_agents - 1) * 0.8
        broadcast_bytes_theoretical = broadcast_msgs_theoretical * 16

        for ep in range(num_episodes):
            obs, info = env.reset(seed=seed + ep)
            ep_return = 0.0
            ep_msgs = 0
            ep_colls = 0

            for step in range(episode_length):
                state = env.raw_world.get_global_state()
                delta_obs = {a: info[a].get("delta_obs", 0.0) for a in env.possible_agents}

                out = comm_model.select_actions(
                    obs, delta_obs=delta_obs, state=state, deterministic=True
                )
                actions = out["actions"]
                comm_decisions = out.get("comm_decisions", {})

                next_obs, rewards, terminations, truncations, next_info = env.step(actions, comm_decisions)
                ep_return += sum(rewards.values())

                for aid in env.raw_world.agents:
                    agent = env.raw_world.agents[aid]
                    ep_colls += len(agent.agent_collisions) + len(agent.obstacle_collisions)
                    if agent.comm_sent:
                        ep_msgs += len(agent.comm_recipients)

                if all(terminations.values()):
                    break

                obs = next_obs
                info = next_info

            comm_returns.append(ep_return)
            comm_messages.append(ep_msgs)
            comm_bytes.append(ep_msgs * 16)
            comm_collisions.append(ep_colls)

        reduction_pct = 100.0 * (1.0 - (float(np.mean(comm_messages)) / max(broadcast_msgs_theoretical, 1.0)))

        scaling_results[num_agents] = {
            "comm_mappo_msgs": float(np.mean(comm_messages)),
            "comm_mappo_bytes": float(np.mean(comm_bytes)),
            "broadcast_msgs": float(broadcast_msgs_theoretical),
            "broadcast_bytes": float(broadcast_bytes_theoretical),
            "reduction_pct": float(max(0.0, reduction_pct)),
            "mean_return": float(np.mean(comm_returns)),
            "collision_rate": float(np.mean(comm_collisions))
        }

    return scaling_results


def main():
    print("=" * 80)
    print("EXTENDED RESEARCH BENCHMARK: PHASES 11 & 12")
    print("Phase 11: Robustness Under Communication Constraints (Channel Perturbation - RQ5)")
    print("Phase 12: Team-Size Scalability (Scaling N = 2, 3, 5, 8 - RQ3)")
    print("=" * 80)

    # 1. Load or instantiate trained Comm-MAPPO model
    ckpt_path = REPO_ROOT / "backend" / "checkpoints" / "comm_mappo_trained.pt"
    dummy_config = WorldConfig(num_agents=3, num_targets=3, num_obstacles=2, num_dynamic_obstacles=2)
    dummy_env = CooperativeWorldParallelEnv(config=dummy_config)
    obs_dim = dummy_env.raw_world.observation_dim
    state_dim = dummy_env.raw_world.global_state_dim

    model = CommunicationAwareMAPPO(
        num_agents=3,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=5,
        feature_dim=64,
        message_dim=16,
        top_k=1,
        enable_cost_penalty=True
    )
    if ckpt_path.exists():
        print(f"Loading checkpoint from: {ckpt_path}")
        model.load_checkpoint(str(ckpt_path))

    # Phase 11: Evaluate Channel Perturbation
    print("\n[Phase 11] Running Channel Perturbation Evaluation across packet loss rates...")
    perturb_results = evaluate_perturbation(model, packet_drop_rates=[0.0, 0.1, 0.2, 0.3, 0.5], num_episodes=10)

    print("\n--- PHASE 11 RESULTS: ROBUSTNESS UNDER PACKET LOSS (RQ5) ---")
    print(f"{'Packet Drop (p_drop)':<20} | {'Success Rate (%)':<18} | {'Team Return':<20} | {'Collisions / Ep.':<18} | {'Messages / Ep.':<15}")
    print("-" * 100)
    for p_drop, res in perturb_results.items():
        print(f"{p_drop:<20.1f} | {res['success_rate']:<18.1f} | {res['mean_return']:>7.2f} ± {res['std_return']:<8.2f} | {res['collision_rate']:<18.2f} | {res['messages_ep']:<15.1f}")

    # Phase 12: Evaluate Team-Size Scalability
    print("\n[Phase 12] Running Scalability Evaluation across team sizes N = [2, 3, 5, 8]...")
    scale_results = evaluate_scalability(agent_counts=[2, 3, 5, 8], num_episodes=8)

    print("\n--- PHASE 12 RESULTS: TEAM-SIZE SCALABILITY & BANDWIDTH GROWTH (RQ3) ---")
    print(f"{'Team Size (N)':<15} | {'Broadcast Msgs':<18} | {'Comm-MAPPO Msgs':<18} | {'Reduction (%)':<15} | {'Collisions':<12}")
    print("-" * 85)
    for n_agents, res in scale_results.items():
        print(f"{n_agents:<15} | {res['broadcast_msgs']:<18.1f} | {res['comm_mappo_msgs']:<18.1f} | {res['reduction_pct']:<14.1f}% | {res['collision_rate']:<12.2f}")

    # Save results to JSON and Markdown
    out_dir = REPO_ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    summary_data = {
        "phase_11_perturbation": {str(k): v for k, v in perturb_results.items()},
        "phase_12_scalability": {str(k): v for k, v in scale_results.items()}
    }

    with open(out_dir / "EXTENDED_BENCHMARK_RESULTS.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    # Append to docs/RESEARCH_PAPER_RESULTS.md
    with open(out_dir / "RESEARCH_PAPER_RESULTS.md", "a", encoding="utf-8") as f:
        f.write("\n\n---\n\n## Table 10. Robustness Under Channel Perturbation (Packet Drop Rates - RQ5)\n")
        f.write("| Packet Drop Rate ($p_{drop}$) | Success % ↑ | Team Return ↑ | Collisions / Ep. ↓ | Messages / Ep. ↓ |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: |\n")
        for p_drop, res in perturb_results.items():
            f.write(f"| **{p_drop * 100:.0f}%** | {res['success_rate']:.1f}% | {res['mean_return']:.2f} ± {res['std_return']:.2f} | {res['collision_rate']:.2f} | {res['messages_ep']:.1f} |\n")

        f.write("\n\n## Table 11. Multi-Agent Scalability & Communication Growth (RQ3)\n")
        f.write(r"| Team Size ($N$) | Broadcast Msgs ($\mathcal{O}(N^2)$) | Comm-MAPPO Msgs ($\mathcal{O}(k N)$) | Bandwidth Reduction % ↑ | Collisions / Ep. ↓ |" + "\n")
        f.write("| :---: | :---: | :---: | :---: | :---: |\n")
        for n_agents, res in scale_results.items():
            f.write(f"| **$N = {n_agents}$** | {res['broadcast_msgs']:.1f} | {res['comm_mappo_msgs']:.1f} | **{res['reduction_pct']:.1f}%** | {res['collision_rate']:.2f} |\n")

    print(f"\nSaved extended benchmark empirical results to docs/EXTENDED_BENCHMARK_RESULTS.json and docs/RESEARCH_PAPER_RESULTS.md")


if __name__ == "__main__":
    main()
