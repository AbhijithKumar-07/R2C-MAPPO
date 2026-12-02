"""
Random Policy Baseline for Multi-Agent Reinforcement Learning.
Used as an initial sanity check and baseline for environment validation.
"""

from typing import Dict, Any, Optional
import numpy as np
import gymnasium as gym


class RandomPolicy:
    """
    Uniform random baseline policy for multi-agent environments.
    Samples actions uniformly from the agent's action space.
    """

    def __init__(self, action_space: gym.Space, seed: Optional[int] = None):
        self.action_space = action_space
        self.rng = np.random.default_rng(seed)

    def select_action(self, observation: np.ndarray) -> Any:
        """Selects a random action from the space."""
        return self.action_space.sample()

    def select_actions(self, observations: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Selects actions for all agents."""
        return {agent_id: self.action_space.sample() for agent_id in observations}


class RandomCommPolicy(RandomPolicy):
    """
    Random policy with optional random communication decisions.
    Generates stochastic communication gating decisions for benchmark comparison.
    """

    def __init__(
        self,
        action_space: gym.Space,
        comm_prob: float = 0.3,
        num_agents: int = 3,
        seed: Optional[int] = None
    ):
        super().__init__(action_space, seed)
        self.comm_prob = comm_prob
        self.num_agents = num_agents

    def select_comm_decisions(self, observations: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Generates stochastic communication transmissions to random teammates."""
        agent_ids = list(observations.keys())
        comm_decisions = {}

        for agent_id in agent_ids:
            should_send = bool(self.rng.random() < self.comm_prob)
            if should_send and len(agent_ids) > 1:
                # Pick a random teammate
                possible_recipients = [aid for aid in agent_ids if aid != agent_id]
                chosen_recipients = [str(self.rng.choice(possible_recipients))]
                comm_decisions[agent_id] = {
                    "send": True,
                    "recipients": chosen_recipients,
                    "bytes": 16,
                }
            else:
                comm_decisions[agent_id] = {
                    "send": False,
                    "recipients": [],
                    "bytes": 0,
                }

        return comm_decisions
