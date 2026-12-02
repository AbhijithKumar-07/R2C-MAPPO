"""
Multi-Agent Rollout Buffer with Generalized Advantage Estimation (GAE-λ).
Stores experience transitions across multi-agent steps and generates minibatches.
"""

from typing import Generator, Dict, Any, Optional
import numpy as np
import torch


class MultiAgentRolloutBuffer:
    """
    Rollout buffer for multi-agent policy optimization.
    Supports both decentralized (IPPO) and centralized (MAPPO) critics.
    """

    def __init__(
        self,
        buffer_size: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        device: torch.device = torch.device("cpu"),
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ):
        self.buffer_size = buffer_size
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.reset()

    def reset(self) -> None:
        """Clears buffer and resets step counter."""
        self.step: int = 0
        self.obs = np.zeros((self.buffer_size, self.num_agents, self.obs_dim), dtype=np.float32)
        self.states = np.zeros((self.buffer_size, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.num_agents), dtype=np.int64)
        self.action_log_probs = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)

    def insert(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        action_log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray
    ) -> None:
        """Inserts one transition step across all agents."""
        if self.step >= self.buffer_size:
            raise IndexError("Buffer overflow: insert called beyond buffer_size")

        self.obs[self.step] = obs
        self.states[self.step] = state
        self.actions[self.step] = actions
        self.action_log_probs[self.step] = action_log_probs
        self.rewards[self.step] = rewards
        self.dones[self.step] = dones
        self.values[self.step] = values

        self.step += 1

    def compute_gae(self, next_values: np.ndarray, next_done: np.ndarray) -> None:
        """
        Computes Generalized Advantage Estimation (GAE-λ) and discounted returns.
        Args:
            next_values: (num_agents,) estimated value of terminal state
            next_done: (num_agents,) terminal flag of final step
        """
        last_gae_lam = np.zeros(self.num_agents, dtype=np.float32)

        for t in reversed(range(self.step)):
            if t == self.step - 1:
                next_non_terminal = 1.0 - next_done
                next_v = next_values
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_v = self.values[t + 1]

            delta = self.rewards[t] + self.gamma * next_v * next_non_terminal - self.values[t]
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[t] = last_gae_lam
            self.returns[t] = self.advantages[t] + self.values[t]

    def get_generator(
        self,
        batch_size: int
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Generates minibatches for PPO training epochs.
        Flattens transitions over (buffer_size * num_agents).
        """
        total_samples = self.step * self.num_agents
        indices = np.random.permutation(total_samples)

        # Flatten arrays across steps and agents
        flat_obs = self.obs[:self.step].reshape(-1, self.obs_dim)
        # For centralized state, repeat per agent so each sample has its step state
        flat_states = np.repeat(self.states[:self.step], self.num_agents, axis=0)
        flat_actions = self.actions[:self.step].reshape(-1)
        flat_log_probs = self.action_log_probs[:self.step].reshape(-1)
        flat_values = self.values[:self.step].reshape(-1)
        flat_advantages = self.advantages[:self.step].reshape(-1)
        flat_returns = self.returns[:self.step].reshape(-1)

        # Normalize advantages over the batch
        adv_mean = np.mean(flat_advantages)
        adv_std = np.std(flat_advantages) + 1e-8
        norm_advantages = (flat_advantages - adv_mean) / adv_std

        for start_idx in range(0, total_samples, batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]

            yield {
                "obs": torch.as_tensor(flat_obs[batch_indices], dtype=torch.float32, device=self.device),
                "states": torch.as_tensor(flat_states[batch_indices], dtype=torch.float32, device=self.device),
                "actions": torch.as_tensor(flat_actions[batch_indices], dtype=torch.int64, device=self.device),
                "old_log_probs": torch.as_tensor(flat_log_probs[batch_indices], dtype=torch.float32, device=self.device),
                "old_values": torch.as_tensor(flat_values[batch_indices], dtype=torch.float32, device=self.device),
                "advantages": torch.as_tensor(norm_advantages[batch_indices], dtype=torch.float32, device=self.device),
                "returns": torch.as_tensor(flat_returns[batch_indices], dtype=torch.float32, device=self.device),
            }
