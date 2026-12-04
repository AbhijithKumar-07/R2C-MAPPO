"""
Masked Multi-Agent Rollout Buffer for Vectorized Continuous-Control CTDE & R2C-MAPPO.
Supports:
- Parallel environments (T, E, N_max, ...)
- Active-agent masks for variable fleet sizes
- Separate terminal vs. truncation GAE bootstrapping
- Exact storage of policy-controlled movement, gate, adaptive K, recipient selection,
  received message context, GRU hidden states, and auxiliary risk/prediction targets.
"""

from __future__ import annotations

from typing import Dict, Generator, Optional
import numpy as np
import torch


class MaskedMultiAgentRolloutBuffer:
    """
    Rollout buffer supporting vectorized environments, variable active robots,
    communication decisions, received message contexts, and recurrent hidden states.
    """

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        max_agents: int,
        obs_dim: int,
        state_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 64,
        comm_context_dim: int = 12,
        max_recipients: int = 3,
        max_cached_peers: int = 3,
        raw_msg_dim: int = 12,
        device: torch.device = torch.device("cpu"),
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.max_agents = max_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.comm_context_dim = comm_context_dim
        self.max_recipients = max_recipients
        self.max_cached_peers = max(int(max_cached_peers), 1)
        self.raw_msg_dim = max(int(raw_msg_dim), 1)
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.reset()

    def reset(self) -> None:
        T, E, N = self.rollout_steps, self.num_envs, self.max_agents
        self.step = 0
        self.obs = np.zeros((T, E, N, self.obs_dim), dtype=np.float32)
        self.states = np.zeros((T, E, self.state_dim), dtype=np.float32)
        self.active_masks = np.zeros((T, E, N), dtype=np.float32)

        self.actions = np.zeros((T, E, N, self.action_dim), dtype=np.float32)
        self.action_log_probs = np.zeros((T, E, N), dtype=np.float32)

        self.gate_decisions = np.zeros((T, E, N), dtype=np.float32)
        self.gate_log_probs = np.zeros((T, E, N), dtype=np.float32)

        self.k_decisions = np.zeros((T, E, N), dtype=np.int64)
        self.k_log_probs = np.zeros((T, E, N), dtype=np.float32)

        self.recipient_slots = np.full((T, E, N, self.max_recipients), -1, dtype=np.int64)
        self.recipient_log_probs = np.zeros((T, E, N), dtype=np.float32)
        self.candidate_feats = np.zeros((T, E, N, N, 6), dtype=np.float32)  # per-pair sender-known features
        self.candidate_masks = np.zeros((T, E, N, N), dtype=np.float32)

        self.comm_contexts = np.zeros((T, E, N, self.comm_context_dim), dtype=np.float32)
        self.cached_raw_slots = np.zeros((T, E, N, self.max_cached_peers, self.raw_msg_dim), dtype=np.float32)
        self.cached_raw_weights = np.zeros((T, E, N, self.max_cached_peers), dtype=np.float32)
        self.tx_staleness = np.ones((T, E, N, 1), dtype=np.float32)
        self.delta_obs = np.zeros((T, E, N, 1), dtype=np.float32)
        self.hidden_states = np.zeros((T, E, N, self.hidden_dim), dtype=np.float32)
        self.risk_targets = np.zeros((T, E, N, 1), dtype=np.float32)

        self.rewards = np.zeros((T, E, N), dtype=np.float32)
        self.dones = np.zeros((T, E, N), dtype=np.float32)
        self.values = np.zeros((T, E, N), dtype=np.float32)

        self.advantages = np.zeros((T, E, N), dtype=np.float32)
        self.returns = np.zeros((T, E, N), dtype=np.float32)

    def insert(
        self,
        obs: np.ndarray,
        states: np.ndarray,
        active_masks: np.ndarray,
        actions: np.ndarray,
        action_log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        gate_decisions: Optional[np.ndarray] = None,
        gate_log_probs: Optional[np.ndarray] = None,
        k_decisions: Optional[np.ndarray] = None,
        k_log_probs: Optional[np.ndarray] = None,
        recipient_slots: Optional[np.ndarray] = None,
        recipient_log_probs: Optional[np.ndarray] = None,
        candidate_feats: Optional[np.ndarray] = None,
        candidate_masks: Optional[np.ndarray] = None,
        comm_contexts: Optional[np.ndarray] = None,
        cached_raw_slots: Optional[np.ndarray] = None,
        cached_raw_weights: Optional[np.ndarray] = None,
        tx_staleness: Optional[np.ndarray] = None,
        delta_obs: Optional[np.ndarray] = None,
        hidden_states: Optional[np.ndarray] = None,
        risk_targets: Optional[np.ndarray] = None,
    ) -> None:
        if self.step >= self.rollout_steps:
            raise IndexError("MaskedMultiAgentRolloutBuffer overflow")

        t = self.step
        self.obs[t] = obs
        self.states[t] = states
        self.active_masks[t] = active_masks
        self.actions[t] = actions
        self.action_log_probs[t] = action_log_probs
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values

        if gate_decisions is not None:
            self.gate_decisions[t] = gate_decisions
        if gate_log_probs is not None:
            self.gate_log_probs[t] = gate_log_probs
        if k_decisions is not None:
            self.k_decisions[t] = k_decisions
        if k_log_probs is not None:
            self.k_log_probs[t] = k_log_probs
        if recipient_slots is not None:
            self.recipient_slots[t] = recipient_slots
        if recipient_log_probs is not None:
            self.recipient_log_probs[t] = recipient_log_probs
        if candidate_feats is not None:
            self.candidate_feats[t] = candidate_feats
        if candidate_masks is not None:
            self.candidate_masks[t] = candidate_masks
        if comm_contexts is not None:
            self.comm_contexts[t] = comm_contexts
        if cached_raw_slots is not None:
            self.cached_raw_slots[t] = cached_raw_slots
        if cached_raw_weights is not None:
            self.cached_raw_weights[t] = cached_raw_weights
        if tx_staleness is not None:
            self.tx_staleness[t] = tx_staleness
        if delta_obs is not None:
            self.delta_obs[t] = delta_obs
        if hidden_states is not None:
            self.hidden_states[t] = hidden_states
        if risk_targets is not None:
            self.risk_targets[t] = risk_targets

        self.step += 1

    def compute_gae(self, next_values: np.ndarray, next_dones: np.ndarray) -> None:
        """
        Computes GAE-lambda across (T, E, N) using `next_values` for truncation bootstrapping.
        """
        T = self.step
        last_gae = np.zeros((self.num_envs, self.max_agents), dtype=np.float32)

        for t in reversed(range(T)):
            if t == T - 1:
                next_non_terminal = 1.0 - next_dones
                next_v = next_values
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_v = self.values[t + 1]

            delta = self.rewards[t] + self.gamma * next_v * next_non_terminal - self.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae * self.active_masks[t]
            self.returns[t] = (self.advantages[t] + self.values[t]) * self.active_masks[t]

    def get_generator(self, batch_size: int) -> Generator[Dict[str, torch.Tensor], None, None]:
        """Yields minibatches restricted strictly to active agent slots."""
        T, E, N = self.step, self.num_envs, self.max_agents
        flat_mask = self.active_masks[:T].reshape(-1)
        active_idx = np.nonzero(flat_mask > 0.5)[0]
        if len(active_idx) == 0:
            return

        np.random.shuffle(active_idx)

        flat_obs = self.obs[:T].reshape(-1, self.obs_dim)[active_idx]
        flat_states = np.repeat(self.states[:T], N, axis=1).reshape(-1, self.state_dim)[active_idx]
        flat_actions = self.actions[:T].reshape(-1, self.action_dim)[active_idx]
        flat_action_lp = self.action_log_probs[:T].reshape(-1)[active_idx]

        flat_gate_dec = self.gate_decisions[:T].reshape(-1)[active_idx]
        flat_gate_lp = self.gate_log_probs[:T].reshape(-1)[active_idx]
        flat_k_dec = self.k_decisions[:T].reshape(-1)[active_idx]
        flat_k_lp = self.k_log_probs[:T].reshape(-1)[active_idx]
        flat_rec_slots = self.recipient_slots[:T].reshape(-1, self.max_recipients)[active_idx]
        flat_rec_lp = self.recipient_log_probs[:T].reshape(-1)[active_idx]
        flat_cand_feats = self.candidate_feats[:T].reshape(-1, N, 6)[active_idx]
        flat_cand_masks = self.candidate_masks[:T].reshape(-1, N)[active_idx]

        flat_comm_ctx = self.comm_contexts[:T].reshape(-1, self.comm_context_dim)[active_idx]
        flat_cached_raw = self.cached_raw_slots[:T].reshape(-1, self.max_cached_peers, self.raw_msg_dim)[active_idx]
        flat_cached_w = self.cached_raw_weights[:T].reshape(-1, self.max_cached_peers)[active_idx]
        flat_tx_stale = self.tx_staleness[:T].reshape(-1, 1)[active_idx]
        flat_delta_obs = self.delta_obs[:T].reshape(-1, 1)[active_idx]
        flat_hidden = self.hidden_states[:T].reshape(-1, self.hidden_dim)[active_idx]
        flat_risk_targets = self.risk_targets[:T].reshape(-1, 1)[active_idx]

        flat_adv = self.advantages[:T].reshape(-1)[active_idx]
        flat_ret = self.returns[:T].reshape(-1)[active_idx]
        flat_val = self.values[:T].reshape(-1)[active_idx]

        adv_mean = float(np.mean(flat_adv))
        adv_std = float(np.std(flat_adv)) + 1e-8
        norm_adv = (flat_adv - adv_mean) / adv_std

        total = len(active_idx)
        for start in range(0, total, batch_size):
            sl = slice(start, start + batch_size)
            yield {
                "obs": torch.as_tensor(flat_obs[sl], dtype=torch.float32, device=self.device),
                "states": torch.as_tensor(flat_states[sl], dtype=torch.float32, device=self.device),
                "actions": torch.as_tensor(flat_actions[sl], dtype=torch.float32, device=self.device),
                "old_action_log_probs": torch.as_tensor(flat_action_lp[sl], dtype=torch.float32, device=self.device),
                "gate_decisions": torch.as_tensor(flat_gate_dec[sl], dtype=torch.float32, device=self.device),
                "old_gate_log_probs": torch.as_tensor(flat_gate_lp[sl], dtype=torch.float32, device=self.device),
                "k_decisions": torch.as_tensor(flat_k_dec[sl], dtype=torch.int64, device=self.device),
                "old_k_log_probs": torch.as_tensor(flat_k_lp[sl], dtype=torch.float32, device=self.device),
                "recipient_slots": torch.as_tensor(flat_rec_slots[sl], dtype=torch.int64, device=self.device),
                "old_recipient_log_probs": torch.as_tensor(flat_rec_lp[sl], dtype=torch.float32, device=self.device),
                "candidate_feats": torch.as_tensor(flat_cand_feats[sl], dtype=torch.float32, device=self.device),
                "candidate_masks": torch.as_tensor(flat_cand_masks[sl], dtype=torch.float32, device=self.device),
                "comm_contexts": torch.as_tensor(flat_comm_ctx[sl], dtype=torch.float32, device=self.device),
                "cached_raw_slots": torch.as_tensor(flat_cached_raw[sl], dtype=torch.float32, device=self.device),
                "cached_raw_weights": torch.as_tensor(flat_cached_w[sl], dtype=torch.float32, device=self.device),
                "tx_staleness": torch.as_tensor(flat_tx_stale[sl], dtype=torch.float32, device=self.device),
                "delta_obs": torch.as_tensor(flat_delta_obs[sl], dtype=torch.float32, device=self.device),
                "hidden_states": torch.as_tensor(flat_hidden[sl], dtype=torch.float32, device=self.device),
                "risk_targets": torch.as_tensor(flat_risk_targets[sl], dtype=torch.float32, device=self.device),
                "advantages": torch.as_tensor(norm_adv[sl], dtype=torch.float32, device=self.device),
                "returns": torch.as_tensor(flat_ret[sl], dtype=torch.float32, device=self.device),
                "old_values": torch.as_tensor(flat_val[sl], dtype=torch.float32, device=self.device),
            }
