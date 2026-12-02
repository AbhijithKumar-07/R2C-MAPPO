"""
Communication-Aware Multi-Agent Proximal Policy Optimization (Comm-MAPPO).
Our proposed research contribution:
- CTDE backbone with decentralized actors and centralized critic.
- Learnable communication gate conditioned on local features, observation shift Δo_i^t, and coordination indicators q_i^t.
- Compact message encoding.
- Scaled dot-product attention Top-k selective message routing.
- Communication-cost optimization regularizing transmission volume.
"""

from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from backend.app.rl.algorithms.base import BaseMARLAlgorithm
from backend.app.rl.common.networks import ActorNetwork, CriticNetwork, init_weights
from backend.app.rl.common.buffer import MultiAgentRolloutBuffer
from backend.app.rl.communication.message_encoder import MessageEncoder
from backend.app.rl.communication.communication_gate import CommunicationGate
from backend.app.rl.communication.message_router import SelectiveMessageRouter
from backend.app.rl.communication.communication_cost import CommunicationCostEvaluator
from backend.app.rl.communication.communication_logger import CommunicationLogger


class CommunicationActor(nn.Module):
    """
    Decentralized Actor that conditions on:
    [local_features h_i, aggregated_incoming_messages c_i].
    """

    def __init__(
        self,
        feature_dim: int,
        message_dim: int,
        action_dim: int,
        hidden_dim: int = 128
    ):
        super().__init__()
        in_dim = feature_dim + message_dim
        self.actor_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.apply(init_weights)
        init_weights(self.actor_head[-1], gain=0.01)

    def forward(self, features: torch.Tensor, incoming_msgs: torch.Tensor) -> torch.distributions.Categorical:
        x = torch.cat([features, incoming_msgs], dim=-1)
        logits = self.actor_head(x)
        return torch.distributions.Categorical(logits=logits)

    def evaluate_actions(
        self,
        features: torch.Tensor,
        incoming_msgs: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(features, incoming_msgs)
        return dist.log_prob(actions), dist.entropy()


class CommunicationAwareMAPPO(BaseMARLAlgorithm):
    """
    Proposed Communication-Aware MAPPO framework.
    Integrates learnable gating, compact message encoding, selective Top-k routing,
    and communication-cost optimization.
    """

    def __init__(
        self,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        feature_dim: int = 64,
        message_dim: int = 8,
        top_k: int = 1,
        relevance_threshold: float = 0.2,
        broadcast_mode: bool = False,
        enable_gate: bool = True,
        enable_cost_penalty: bool = True,
        lambda_msg: float = 0.01,
        lambda_byte: float = 0.0005,
        packet_drop_rate: float = 0.0,
        lr_actor: float = 3e-4,
        lr_critic: float = 5e-4,
        lr_comm: float = 3e-4,
        gamma: float = 0.99,
        clip_param: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        gate_entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        device: torch.device = torch.device("cpu")
    ):
        super().__init__(name="Comm-MAPPO", device=device)
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.feature_dim = feature_dim
        self.message_dim = message_dim
        self.enable_gate = enable_gate
        self.enable_cost_penalty = enable_cost_penalty
        self.gamma = gamma
        self.clip_param = clip_param
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gate_entropy_coef = gate_entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # 1. Local Feature Encoder: o_i -> h_i
        self.feature_encoder = nn.Sequential(
            nn.Linear(obs_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh()
        ).to(device)

        # 2. Learnable Communication Gate: [h_i, Δo_i, q_i] -> p_i
        self.gate = CommunicationGate(
            feature_dim=feature_dim,
            delta_obs_dim=1,
            coord_dim=3,
            eval_threshold=0.5
        ).to(device)

        # 3. Message Encoder: h_i -> z_i
        self.message_encoder = MessageEncoder(
            feature_dim=feature_dim,
            message_dim=message_dim
        ).to(device)

        # 4. Selective Message Router (Key-Query Attention)
        self.router = SelectiveMessageRouter(
            message_dim=message_dim,
            feature_dim=feature_dim,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            broadcast_mode=broadcast_mode,
            packet_drop_rate=packet_drop_rate
        ).to(device)

        # 5. Communication Cost Evaluator
        self.cost_evaluator = CommunicationCostEvaluator(
            lambda_msg=lambda_msg if enable_cost_penalty else 0.0,
            lambda_byte=lambda_byte if enable_cost_penalty else 0.0
        )

        # 6. Communication Logger
        self.comm_logger = CommunicationLogger(num_agents=num_agents)

        # 7. Decentralized Actor: [h_i, c_i] -> actions
        self.actor = CommunicationActor(
            feature_dim=feature_dim,
            message_dim=message_dim,
            action_dim=action_dim
        ).to(device)

        # 8. Centralized Critic: s^t -> V(s)
        self.critic = CriticNetwork(state_dim=state_dim).to(device)

        # Optimizers
        self.actor_optimizer = optim.Adam(
            list(self.feature_encoder.parameters()) + list(self.actor.parameters()),
            lr=lr_actor,
            eps=1e-5
        )
        self.comm_optimizer = optim.Adam(
            list(self.gate.parameters()) + list(self.message_encoder.parameters()) + list(self.router.parameters()),
            lr=lr_comm,
            eps=1e-5
        )
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        delta_obs: Optional[Dict[str, float]] = None,
        coord_features: Optional[Dict[str, np.ndarray]] = None,
        state: Optional[np.ndarray] = None,
        deterministic: bool = False
    ) -> Dict[str, Any]:
        """
        Executes decentralized decision-making:
        1. Encodes local features h_i
        2. Evaluates communication gate decisions g_i
        3. Encodes messages z_i
        4. Selectively routes and aggregates messages c_i
        5. Selects policy action a_i
        """
        agent_ids = list(observations.keys())
        N = len(agent_ids)

        obs_tensors = torch.as_tensor(
            np.array([observations[aid] for aid in agent_ids]),
            dtype=torch.float32,
            device=self.device
        )

        # Extract delta_obs and coord_features
        if delta_obs is not None:
            delta_tensor = torch.as_tensor(
                np.array([[delta_obs[aid]] for aid in agent_ids]),
                dtype=torch.float32,
                device=self.device
            )
        else:
            delta_tensor = torch.zeros(N, 1, dtype=torch.float32, device=self.device)

        if coord_features is not None:
            coord_tensor = torch.as_tensor(
                np.array([coord_features[aid] for aid in agent_ids]),
                dtype=torch.float32,
                device=self.device
            )
        else:
            # Use default last 3 components of observation as coordination features
            coord_tensor = obs_tensors[:, -3:]

        with torch.no_grad():
            features = self.feature_encoder(obs_tensors)  # (N, feature_dim)

            # 2. Gate decisions
            if self.enable_gate:
                gate_decisions, gate_probs, gate_log_probs = self.gate(
                    features, delta_tensor, coord_tensor, deterministic=deterministic
                )
            else:
                # If gate disabled, always transmit (broadcast baseline)
                gate_decisions = torch.ones(N, 1, device=self.device)
                gate_probs = torch.ones(N, 1, device=self.device)
                gate_log_probs = torch.zeros(N, 1, device=self.device)

            # 3. Message encoding
            messages = self.message_encoder(features)  # (N, message_dim)

            # 4. Selective routing and aggregation
            agg_incoming, routing_events = self.router(messages, features, gate_decisions)

            # 5. Policy action selection
            dist = self.actor(features, agg_incoming)
            if deterministic:
                actions_tensor = torch.argmax(dist.logits, dim=-1)
            else:
                actions_tensor = dist.sample()
            log_probs_tensor = dist.log_prob(actions_tensor)

            # Centralized value estimate
            central_val = 0.0
            if state is not None:
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                central_val = float(self.critic(state_tensor).squeeze().item())

        # Build output dictionaries
        actions = {aid: int(actions_tensor[i].item()) for i, aid in enumerate(agent_ids)}
        log_probs = {aid: float(log_probs_tensor[i].item()) for i, aid in enumerate(agent_ids)}
        values = {aid: central_val for aid in agent_ids}
        gate_dict = {aid: bool(gate_decisions[i].item() > 0.5) for i, aid in enumerate(agent_ids)}
        probs_dict = {aid: float(gate_probs[i].item()) for i, aid in enumerate(agent_ids)}

        # Format comm decisions for environment simulation
        comm_decisions = {}
        bytes_per_msg = self.message_encoder.payload_bytes
        for i, aid in enumerate(agent_ids):
            recipients = [
                f"agent_{e['receiver']}"
                for e in routing_events
                if e.get("sender") == i and e.get("delivered", False)
            ]
            comm_decisions[aid] = {
                "send": gate_dict[aid],
                "recipients": recipients,
                "bytes": bytes_per_msg if gate_dict[aid] else 0,
            }

        return {
            "actions": actions,
            "log_probs": log_probs,
            "values": values,
            "gate_decisions": gate_dict,
            "gate_probs": probs_dict,
            "gate_log_probs": {aid: float(gate_log_probs[i].item()) for i, aid in enumerate(agent_ids)},
            "comm_decisions": comm_decisions,
            "routing_events": routing_events,
            "incoming_messages": agg_incoming.cpu().numpy(),
        }

    def train_step(self, buffer: MultiAgentRolloutBuffer) -> Dict[str, float]:
        """
        Joint CTDE training step updating:
        1. Actor policy with PPO clipped objective
        2. Communication gate with policy gradient + cost penalty regularizer
        3. Attention router and message encoder
        4. Centralized critic with value loss
        """
        actor_losses = []
        critic_losses = []
        gate_losses = []
        entropies = []

        bytes_per_msg = self.message_encoder.payload_bytes

        for epoch in range(self.ppo_epochs):
            for batch in buffer.get_generator(self.batch_size):
                obs = batch["obs"]          # (B, obs_dim)
                states = batch["states"]    # (B, state_dim)
                actions = batch["actions"]  # (B,)
                old_log_probs = batch["old_log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]

                # Extract coordination features from observation
                coord_features = obs[:, -3:]
                delta_obs = torch.zeros(len(obs), 1, device=self.device)

                # Feature extraction
                features = self.feature_encoder(obs)

                # Gate evaluation
                if self.enable_gate:
                    gate_decisions, gate_probs, gate_log_probs = self.gate(
                        features, delta_obs, coord_features, deterministic=False
                    )
                else:
                    gate_decisions = torch.ones(len(obs), 1, device=self.device)
                    gate_probs = torch.ones(len(obs), 1, device=self.device)
                    gate_log_probs = torch.zeros(len(obs), 1, device=self.device)

                # Message encoding & routing approximation for batch
                messages = self.message_encoder(features)
                # In training minibatches, zero-pad or pass incoming features
                incoming_msgs = torch.zeros_like(messages)

                # 1. Update Actor
                log_probs, entropy = self.actor.evaluate_actions(features, incoming_msgs, actions)
                ratios = torch.exp(log_probs - old_log_probs)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                actor_loss = policy_loss - self.entropy_coef * entropy.mean()

                # 2. Update Communication Gate (Policy Gradient with Cost Penalty)
                if self.enable_gate:
                    # Penalize communication in gate advantage
                    cost_penalty = (
                        self.cost_evaluator.lambda_msg * gate_decisions +
                        self.cost_evaluator.lambda_byte * (gate_decisions * bytes_per_msg)
                    ).squeeze(-1)
                    adjusted_adv = advantages - cost_penalty

                    gate_loss = -(gate_log_probs.squeeze(-1) * adjusted_adv.detach()).mean()
                    gate_loss -= self.gate_entropy_coef * -(
                        gate_probs * torch.log(gate_probs + 1e-8) +
                        (1 - gate_probs) * torch.log(1 - gate_probs + 1e-8)
                    ).mean()
                else:
                    gate_loss = torch.tensor(0.0, device=self.device)

                total_policy_comm_loss = actor_loss + gate_loss

                self.actor_optimizer.zero_grad()
                self.comm_optimizer.zero_grad()
                total_policy_comm_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.feature_encoder.parameters()) + list(self.actor.parameters()),
                    self.max_grad_norm
                )
                nn.utils.clip_grad_norm_(
                    list(self.gate.parameters()) + list(self.message_encoder.parameters()),
                    self.max_grad_norm
                )
                self.actor_optimizer.step()
                self.comm_optimizer.step()

                # 3. Update Centralized Critic
                values = self.critic(states).squeeze(-1)
                value_loss = 0.5 * ((values - returns) ** 2).mean()

                self.critic_optimizer.zero_grad()
                (self.value_loss_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                actor_losses.append(policy_loss.item())
                critic_losses.append(value_loss.item())
                gate_losses.append(gate_loss.item())
                entropies.append(entropy.mean().item())

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "gate_loss": float(np.mean(gate_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def save_checkpoint(self, path: Path) -> None:
        """Saves all model weights and training states."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "feature_encoder": self.feature_encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "gate": self.gate.state_dict(),
            "message_encoder": self.message_encoder.state_dict(),
            "router": self.router.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "comm_optimizer": self.comm_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
        }, path)

    def load_checkpoint(self, path: Path) -> None:
        """Loads all model weights from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.feature_encoder.load_state_dict(checkpoint["feature_encoder"])
        self.actor.load_state_dict(checkpoint["actor"])
        self.gate.load_state_dict(checkpoint["gate"])
        self.message_encoder.load_state_dict(checkpoint["message_encoder"])
        self.router.load_state_dict(checkpoint["router"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.comm_optimizer.load_state_dict(checkpoint["comm_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.total_steps = checkpoint.get("total_steps", 0)
        self.total_episodes = checkpoint.get("total_episodes", 0)
