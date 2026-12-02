"""
Independent Proximal Policy Optimization (IPPO).
Each agent trains its own independent policy and decentralized value function.
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

from backend.app.rl.algorithms.base import BaseMARLAlgorithm
from backend.app.rl.common.networks import ActorNetwork, CriticNetwork
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer


class IPPO(BaseMARLAlgorithm):
    """
    Independent PPO baseline.
    Decentralized actors and decentralized critics per agent.
    """

    def __init__(
        self,
        num_agents: int,
        obs_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        clip_param: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        device: torch.device = torch.device("cpu")
    ):
        super().__init__(name="IPPO", device=device)
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.clip_param = clip_param
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # Independent actor and decentralized critic per agent
        self.actors: nn.ModuleList = nn.ModuleList([
            ActorNetwork(obs_dim, action_dim).to(device)
            for _ in range(num_agents)
        ])
        self.critics: nn.ModuleList = nn.ModuleList([
            CriticNetwork(obs_dim).to(device)  # Decentralized: input is local obs
            for _ in range(num_agents)
        ])

        # Separate optimizers per agent
        self.optimizers: List[optim.Optimizer] = [
            optim.Adam(
                list(self.actors[i].parameters()) + list(self.critics[i].parameters()),
                lr=lr,
                eps=1e-5
            )
            for i in range(num_agents)
        ]

    def select_actions(
        self,
        observations: Dict[str, Any],
        deterministic: bool = False
    ) -> Dict[str, Any]:
        """Selects actions and estimates values for each agent."""
        actions: Dict[str, int] = {}
        log_probs: Dict[str, float] = {}
        values: Dict[str, float] = {}

        for i, (agent_id, obs) in enumerate(observations.items()):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                dist = self.actors[i](obs_tensor)
                if deterministic:
                    action = torch.argmax(dist.logits, dim=-1)
                else:
                    action = dist.sample()
                log_prob = dist.log_prob(action)
                val = self.critics[i](obs_tensor)

            actions[agent_id] = int(action.item())
            log_probs[agent_id] = float(log_prob.item())
            values[agent_id] = float(val.squeeze().item())

        return {
            "actions": actions,
            "log_probs": log_probs,
            "values": values
        }

    def train_step(self, buffer: MultiAgentRolloutBuffer) -> Dict[str, float]:
        """Updates actors and critics using PPO."""
        actor_losses = []
        critic_losses = []
        entropies = []

        # Train each agent independently over its slice of transitions
        for epoch in range(self.ppo_epochs):
            for i in range(self.num_agents):
                agent_obs = torch.as_tensor(buffer.obs[:buffer.step, i], dtype=torch.float32, device=self.device)
                agent_actions = torch.as_tensor(buffer.actions[:buffer.step, i], dtype=torch.int64, device=self.device)
                agent_old_log_probs = torch.as_tensor(buffer.action_log_probs[:buffer.step, i], dtype=torch.float32, device=self.device)
                agent_returns = torch.as_tensor(buffer.returns[:buffer.step, i], dtype=torch.float32, device=self.device)
                agent_adv = torch.as_tensor(buffer.advantages[:buffer.step, i], dtype=torch.float32, device=self.device)

                # Normalize advantage per agent
                norm_adv = (agent_adv - agent_adv.mean()) / (agent_adv.std() + 1e-8)

                # Forward passes
                log_probs, entropy = self.actors[i].evaluate_actions(agent_obs, agent_actions)
                values = self.critics[i](agent_obs).squeeze(-1)

                # PPO clipped policy loss
                ratios = torch.exp(log_probs - agent_old_log_probs)
                surr1 = ratios * norm_adv
                surr2 = torch.clamp(ratios, 1.0 - self.clip_param, 1.0 + self.clip_param) * norm_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Critic value loss
                value_loss = 0.5 * ((values - agent_returns) ** 2).mean()

                # Total loss
                total_loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                self.optimizers[i].zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actors[i].parameters()) + list(self.critics[i].parameters()),
                    self.max_grad_norm
                )
                self.optimizers[i].step()

                actor_losses.append(policy_loss.item())
                critic_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())

        return {
            "actor_loss": float(sum(actor_losses) / max(len(actor_losses), 1)),
            "critic_loss": float(sum(critic_losses) / max(len(critic_losses), 1)),
            "entropy": float(sum(entropies) / max(len(entropies), 1)),
        }

    def save_checkpoint(self, path: Path) -> None:
        """Saves checkpoints to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "actors": [a.state_dict() for a in self.actors],
            "critics": [c.state_dict() for c in self.critics],
            "optimizers": [o.state_dict() for o in self.optimizers],
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes
        }, path)

    def load_checkpoint(self, path: Path) -> None:
        """Loads checkpoints from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        for i, a in enumerate(self.actors):
            a.load_state_dict(checkpoint["actors"][i])
        for i, c in enumerate(self.critics):
            c.load_state_dict(checkpoint["critics"][i])
        for i, o in enumerate(self.optimizers):
            o.load_state_dict(checkpoint["optimizers"][i])
        self.total_steps = checkpoint.get("total_steps", 0)
        self.total_episodes = checkpoint.get("total_episodes", 0)
