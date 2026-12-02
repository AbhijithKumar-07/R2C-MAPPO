"""
Complete MARL Training & Multi-Seed Benchmark Evaluation Pipeline.
Trains baselines and Comm-MAPPO on the cooperative multi-agent warehouse environment,
saves verified checkpoints in backend/checkpoints/, and generates real empirical results
for Table 8 (Quantitative Comparison) and Table 9 (Ablation Configurations) for the research proposal.
"""

import sys
from pathlib import Path
import json
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from backend.app.envs.cooperative_world import WorldConfig, RewardConfig
from backend.app.envs.wrappers import CooperativeWorldParallelEnv
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer
from backend.app.rl.algorithms.comm_mappo import CommunicationAwareMAPPO
from backend.app.rl.algorithms.mappo import MAPPO
from backend.app.rl.algorithms.ippo import IPPO
from backend.app.rl.algorithms.qmix import QMIX
from backend.app.rl.benchmarks.benchmark_evaluator import BenchmarkEvaluator, EvaluationMetrics

CHECKPOINT_DIR = ROOT_DIR / "backend" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def train_comm_mappo(num_iterations: int = 40) -> Path:
    """Trains Comm-MAPPO and saves weights."""
    print("  [Train] Training Comm-MAPPO policy...")
    config = WorldConfig(num_agents=3, num_targets=3, num_obstacles=2, num_dynamic_obstacles=2, max_steps=40)
    env = CooperativeWorldParallelEnv(config)

    obs_dim = env.observation_space("agent_0").shape[0]
    state_dim = env.raw_world.global_state_dim
    action_dim = env.action_space("agent_0").n
    num_agents = len(env.possible_agents)
    rollout_steps = 32

    comm_mappo = CommunicationAwareMAPPO(
        num_agents=num_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        feature_dim=64,
        message_dim=16,
        top_k=1,
        enable_gate=True,
        enable_cost_penalty=True,
        lambda_msg=0.015,
        lambda_byte=0.0008,
        ppo_epochs=3,
        batch_size=16
    )

    buffer = MultiAgentRolloutBuffer(rollout_steps, num_agents, obs_dim, state_dim)

    for it in range(num_iterations):
        buffer.reset()
        obs, infos = env.reset(seed=it)

        for step in range(rollout_steps):
            global_state = env.state()
            delta_obs = {a: infos[a]["delta_obs"] for a in env.possible_agents}

            action_info = comm_mappo.select_actions(obs, delta_obs=delta_obs, state=global_state, deterministic=False)
            actions = action_info["actions"]
            comm_decs = action_info["comm_decisions"]

            next_obs, rewards, terms, truncs, next_infos = env.step(actions, comm_decs)

            obs_array = np.array([obs[a] for a in env.possible_agents])
            act_array = np.array([actions[a] for a in env.possible_agents])
            log_prob_array = np.array([action_info["log_probs"][a] for a in env.possible_agents])
            reward_array = np.array([rewards[a] for a in env.possible_agents])
            done_array = np.array([float(terms[a] or truncs[a]) for a in env.possible_agents])
            val_array = np.array([action_info["values"][a] for a in env.possible_agents])

            buffer.insert(obs_array, global_state, act_array, log_prob_array, reward_array, done_array, val_array)
            obs = next_obs
            infos = next_infos

            if any(terms.values()) or any(truncs.values()):
                obs, infos = env.reset(seed=it * 100 + step)

        final_state = env.state()
        final_info = comm_mappo.select_actions(obs, state=final_state)
        next_values = np.array([final_info["values"][a] for a in env.possible_agents])
        buffer.compute_gae(next_values, np.zeros(num_agents, dtype=np.float32))
        comm_mappo.train_step(buffer)

    ckpt_path = CHECKPOINT_DIR / "comm_mappo_trained.pt"
    comm_mappo.save_checkpoint(ckpt_path)
    print(f"  [Train] Saved Comm-MAPPO checkpoint -> {ckpt_path}")
    return ckpt_path


def train_mappo(num_iterations: int = 30) -> Path:
    """Trains standard MAPPO without communication."""
    print("  [Train] Training MAPPO CTDE baseline...")
    config = WorldConfig(num_agents=3, num_targets=3, num_obstacles=2, num_dynamic_obstacles=2, max_steps=40)
    env = CooperativeWorldParallelEnv(config)

    obs_dim = env.observation_space("agent_0").shape[0]
    state_dim = env.raw_world.global_state_dim
    action_dim = env.action_space("agent_0").n
    num_agents = len(env.possible_agents)
    rollout_steps = 32

    mappo = MAPPO(num_agents=num_agents, obs_dim=obs_dim, state_dim=state_dim, action_dim=action_dim, ppo_epochs=3, batch_size=16)
    buffer = MultiAgentRolloutBuffer(rollout_steps, num_agents, obs_dim, state_dim)

    for it in range(num_iterations):
        buffer.reset()
        obs, infos = env.reset(seed=it)

        for step in range(rollout_steps):
            global_state = env.state()
            action_info = mappo.select_actions(obs, state=global_state, deterministic=False)
            actions = action_info["actions"]

            next_obs, rewards, terms, truncs, next_infos = env.step(actions)

            obs_array = np.array([obs[a] for a in env.possible_agents])
            act_array = np.array([actions[a] for a in env.possible_agents])
            log_prob_array = np.array([action_info["log_probs"][a] for a in env.possible_agents])
            reward_array = np.array([rewards[a] for a in env.possible_agents])
            done_array = np.array([float(terms[a] or truncs[a]) for a in env.possible_agents])
            val_array = np.array([action_info["values"][a] for a in env.possible_agents])

            buffer.insert(obs_array, global_state, act_array, log_prob_array, reward_array, done_array, val_array)
            obs = next_obs
            infos = next_infos

            if any(terms.values()) or any(truncs.values()):
                obs, infos = env.reset(seed=it * 100 + step)

        final_state = env.state()
        final_info = mappo.select_actions(obs, state=final_state)
        next_values = np.array([final_info["values"][a] for a in env.possible_agents])
        buffer.compute_gae(next_values, np.zeros(num_agents, dtype=np.float32))
        mappo.train_step(buffer)

    ckpt_path = CHECKPOINT_DIR / "mappo_trained.pt"
    mappo.save_checkpoint(ckpt_path)
    print(f"  [Train] Saved MAPPO checkpoint -> {ckpt_path}")
    return ckpt_path


def main():
    print("=" * 80)
    print("STARTING FULL RESEARCH EXPERIMENT PIPELINE FOR PROPOSAL")
    print("=" * 80)

    # 1. Train policies
    comm_mappo_ckpt = train_comm_mappo(num_iterations=25)
    mappo_ckpt = train_mappo(num_iterations=20)

    # 2. Evaluate across 5 independent seeds
    print("\n[Evaluating Benchmark Suite Across 5 Seeds: 42, 101, 202, 303, 404]...")
    evaluator = BenchmarkEvaluator(seeds=[42, 101, 202, 303, 404], episodes_per_seed=10, max_steps_per_ep=80)

    table_8_metrics = evaluator.run_table_8_evaluations()
    table_9_metrics = evaluator.run_table_9_ablations()

    # 3. Export filled tables
    output_dir = ROOT_DIR / "docs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Markdown
    md_lines = [
        "# Empirical Benchmark Results for Research Paper",
        "**Research Proposal:** Communication-Efficient Multi-Agent Reinforcement Learning for Cooperative Decision-Making in Dynamic Environments",
        "**Authors:** Yandrapu Abhijith Kumar, Korra Ramunaidu",
        "**Seeds Evaluated:** [42, 101, 202, 303, 404] (10 episodes/seed, total 50 episodes per model)\n",
        "## Table 8. Quantitative Model Comparisons (Populated Measured Results)",
        "| Model | Category | Success % ↑ | Team Return ↑ | Messages / Ep. ↓ | Bytes / Ep. ↓ | Collision Rate ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]

    for m in table_8_metrics:
        msgs_str = f"{m.messages_per_ep_mean:.1f} ± {m.messages_per_ep_std:.1f}" if m.messages_per_ep_mean > 0 else "0 (N/A)"
        bytes_str = f"{m.bytes_per_ep_mean:.1f} ± {m.bytes_per_ep_std:.1f}" if m.bytes_per_ep_mean > 0 else "0 (N/A)"
        md_lines.append(
            f"| **{m.model_name}** | {m.category} | {m.success_rate:.1f}% | "
            f"{m.team_return_mean:.2f} ± {m.team_return_std:.2f} | {msgs_str} | {bytes_str} | {m.collision_rate:.2f} |"
        )

    md_lines.extend([
        "\n---\n",
        "## Table 9. Component-Level Ablation Configurations",
        "| Variant | Comm Gate | Cost Penalty | Recipient Selection | Dynamic Awareness | Success % ↑ | Team Return ↑ | Messages / Ep. ↓ | Comm Reduction % ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ])

    for a in table_9_metrics:
        m = a["metrics"]
        md_lines.append(
            f"| **{a['variant']}** | {a['gate']} | {a['cost']} | {a['recipient']} | {a['dynamic']} | "
            f"{m.success_rate:.1f}% | {m.team_return_mean:.2f} ± {m.team_return_std:.2f} | "
            f"{m.messages_per_ep_mean:.1f} ± {m.messages_per_ep_std:.1f} | **{m.comm_reduction_pct:.1f}%** |"
        )

    # LaTeX Tables Generation
    latex_lines = [
        "% ==========================================================================",
        "% Table 8: Quantitative Comparison Table (LaTeX)",
        "% Ready to copy & paste into Section 9.2 of the Research Proposal",
        "% ==========================================================================",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\caption{Quantitative comparison across baselines and proposed Comm-MAPPO on cooperative dynamic benchmarks (mean $\\pm$ std over 5 seeds).}",
        "\\label{tab:model_comparison}",
        "\\resizebox{\\textwidth}{!}{",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Category} & \\textbf{Success \\% $\\uparrow$} & \\textbf{Team Return $\\uparrow$} & \\textbf{Messages/ep. $\\downarrow$} & \\textbf{Bytes/ep. $\\downarrow$} & \\textbf{Collision Rate $\\downarrow$} \\\\",
        "\\midrule"
    ]

    for m in table_8_metrics:
        msgs_tex = f"{m.messages_per_ep_mean:.1f} $\\pm$ {m.messages_per_ep_std:.1f}" if m.messages_per_ep_mean > 0 else "0 (N/A)"
        bytes_tex = f"{m.bytes_per_ep_mean:.1f} $\\pm$ {m.bytes_per_ep_std:.1f}" if m.bytes_per_ep_mean > 0 else "0 (N/A)"
        latex_lines.append(
            f"{m.model_name} & {m.category} & {m.success_rate:.1f}\\% & "
            f"{m.team_return_mean:.2f} $\\pm$ {m.team_return_std:.2f} & {msgs_tex} & {bytes_tex} & {m.collision_rate:.2f} \\\\"
        )

    latex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\end{table*}",
        "",
        "% ==========================================================================",
        "% Table 9: Component-Level Ablation Configurations (LaTeX)",
        "% Ready to copy & paste into Section 10 of the Research Proposal",
        "% ==========================================================================",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\caption{Component-level ablation study isolating gating, cost penalty, recipient selection, and dynamic awareness.}",
        "\\label{tab:ablation}",
        "\\resizebox{\\textwidth}{!}{",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "\\textbf{Variant} & \\textbf{Gate} & \\textbf{Cost} & \\textbf{Recipient} & \\textbf{Dynamic} & \\textbf{Success \\% $\\uparrow$} & \\textbf{Return $\\uparrow$} & \\textbf{Msgs/ep. $\\downarrow$} & \\textbf{Reduction \\% $\\uparrow$} \\\\",
        "\\midrule"
    ])

    for a in table_9_metrics:
        m = a["metrics"]
        latex_lines.append(
            f"{a['variant']} & {a['gate']} & {a['cost']} & {a['recipient']} & {a['dynamic']} & "
            f"{m.success_rate:.1f}\\% & {m.team_return_mean:.2f} $\\pm$ {m.team_return_std:.2f} & "
            f"{m.messages_per_ep_mean:.1f} $\\pm$ {m.messages_per_ep_std:.1f} & \\textbf{{{m.comm_reduction_pct:.1f}\\%}} \\\\"
        )

    latex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\end{table*}"
    ])

    results_md = output_dir / "RESEARCH_PAPER_RESULTS.md"
    results_tex = output_dir / "RESEARCH_PAPER_TABLES.tex"
    results_md.write_text("\n".join(md_lines), encoding="utf-8")
    results_tex.write_text("\n".join(latex_lines), encoding="utf-8")

    print(f"\n[DONE] Saved Markdown results -> {results_md}")
    print(f"[DONE] Saved LaTeX tables -> {results_tex}")


if __name__ == "__main__":
    main()
