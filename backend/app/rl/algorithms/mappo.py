"""
Multi-Agent Proximal Policy Optimization (MAPPO).
Implements Centralized Training with Decentralized Execution (CTDE).
Actors condition on decentralized local observations.
The Critic conditions on the centralized global state during training.
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from backend.app.rl.algorithms.base import BaseMARLAlgorithm
from backend.app.rl.common.networks import ActorNetwork, CriticNetwork
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer


class MAPPO(BaseMARLAlgorithm):
    """
    Standard MAPPO with Centralized Training and Decentralized Execution (CTDE).
    Features decentralized actor networks and a centralized critic network.
    """

    def __init__(
        self,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        lr_actor: float = 3e-4,
        lr_critic: float = 5e-4,
        gamma: float = 0.99,
        clip_param: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 5,
        batch_size: int = 64,
        share_actor_params: bool = True,
        device: torch.device = torch.device("cpu")
    ):
        super().__init__(name="MAPPO", device=device)
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.clip_param = clip_param
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.share_actor_params = share_actor_params

        # Decentralized Actor(s)
        if share_actor_params:
            self.actor = ActorNetwork(obs_dim, action_dim).to(device)
            self.actors = [self.actor] * num_agents
            self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor, eps=1e-5)
        else:
            self.actors = nn.ModuleList([
                ActorNetwork(obs_dim, action_dim).to(device)
                for _ in range(num_agents)
            ])
            self.actor_optimizer = optim.Adam(self.actors.parameters(), lr=lr_actor, eps=1e-5)

        # Centralized Critic conditions on global state s^t during training
        self.critic = CriticNetwork(state_dim).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)

    def select_actions(
        self,
        observations: Dict[str, Any],
        state: Optional[np.ndarray] = None,
        deterministic: bool = False
    ) -> Dict[str, Any]:
        """
        Decentralized execution: actors consume only their own local observation.
        If global state is provided, the centralized critic evaluates V(s).
        """
        actions: Dict[str, int] = {}
        log_probs: Dict[str, float] = {}
        values: Dict[str, float] = {}

        # If global state is provided, compute centralized value estimate
        central_val = 0.0
        if state is not None:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                val = self.critic(state_tensor)
                central_val = float(val.squeeze().item())

        for i, (agent_id, obs) in enumerate(observations.items()):
            actor = self.actors[i]
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                dist = actor(obs_tensor)
                if deterministic:
                    action = torch.argmax(dist.logits, dim=-1)
                else:
                    action = dist.sample()
                log_prob = dist.log_prob(action)

            actions[agent_id] = int(action.item())
            log_probs[agent_id] = float(log_prob.item())
            # For MAPPO CTDE, each agent receives the shared team value V(s)
            values[agent_id] = central_val

        return {
            "actions": actions,
            "log_probs": log_probs,
            "values": values
        }

    def train_step(self, buffer: MultiAgentRolloutBuffer) -> Dict[str, float]:
        """
        PPO update step over rollout buffer transitions:
        Updates actors with PPO clipped surrogate objective and centralized critic with MSE.
        """
        actor_losses = []
        critic_losses = []
        entropies = []

        for epoch in range(self.ppo_epochs):
            for batch in buffer.get_generator(self.batch_size):
                obs = batch["obs"]
                states = batch["states"]
                actions = batch["actions"]
                old_log_probs = batch["old_log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]

                # 1. Update Decentralized Actor
                if self.share_actor_params:
                    log_probs, entropy = self.actor.evaluate_actions(obs, actions)
                else:
                    # Evaluate each agent's own actor network when parameters are unshared
                    agent_idx = batch.get("agent_ids")
                    if agent_idx is not None:
                        lp_list = []
                        ent_list = []
                        for idx_in_b in range(obs.shape[0]):
                            aid_i = int(agent_idx[idx_in_b].item()) % len(self.actors)
                            lp_i, ent_i = self.actors[aid_i].evaluate_actions(
                                obs[idx_in_b : idx_in_b + 1], actions[idx_in_b : idx_in_b + 1]
                            )
                            lp_list.append(lp_i)
                            ent_list.append(ent_i)
                        log_probs = torch.cat(lp_list, dim=0)
                        entropy = torch.cat(ent_list, dim=0)
                    else:
                        log_probs, entropy = self.actors[0].evaluate_actions(obs, actions)

                ratios = torch.exp(log_probs - old_log_probs)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                actor_loss = policy_loss - self.entropy_coef * entropy.mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters() if self.share_actor_params else self.actors.parameters(),
                    self.max_grad_norm
                )
                self.actor_optimizer.step()

                # 2. Update Centralized Critic using global state s
                values = self.critic(states).squeeze(-1)
                value_loss = 0.5 * ((values - returns) ** 2).mean()

                self.critic_optimizer.zero_grad()
                (self.value_loss_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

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
            "actor": self.actor.state_dict() if self.share_actor_params else [a.state_dict() for a in self.actors],
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes
        }, path)

    def load_checkpoint(self, path: Path) -> None:
        """Loads checkpoints from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        if self.share_actor_params:
            self.actor.load_state_dict(checkpoint["actor"])
        else:
            for i, a in enumerate(self.actors):
                a.load_state_dict(checkpoint["actor"][i])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.total_steps = checkpoint.get("total_steps", 0)
        self.total_episodes = checkpoint.get("total_episodes", 0)
