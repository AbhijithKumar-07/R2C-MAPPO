"""
PettingZoo ParallelEnv wrappers and vectorized headless runners.
Conforms strictly to the Farama PettingZoo ParallelEnv specification.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv

from backend.app.envs.cooperative_world import CooperativeWorld2D, WorldConfig, RewardConfig
from backend.app.envs.warehouse_env import WarehouseEnv, WarehouseConfig, WarehouseRewardConfig


class CooperativeWorldParallelEnv(ParallelEnv):
    """
    PettingZoo ParallelEnv wrapper for CooperativeWorld2D.
    Standardized interface for all MARL algorithms (IPPO, MAPPO, Comm-MAPPO, QMIX).
    """

    metadata = {
        "render_modes": ["json", "human", "rgb_array"],
        "name": "cooperative_world_2d_v1",
    }

    def __init__(
        self,
        config: Optional[WorldConfig] = None,
        reward_config: Optional[RewardConfig] = None,
        render_mode: Optional[str] = "json",
    ):
        super().__init__()
        self.raw_world = CooperativeWorld2D(config, reward_config)
        self.render_mode = render_mode
        self.possible_agents = [f"agent_{i}" for i in range(self.raw_world.config.num_agents)]
        self.agents = list(self.possible_agents)

        # Initialize environment to measure exact observation dimension
        sample_obs, _ = self.raw_world.reset(seed=0)
        self._obs_dim = len(sample_obs[self.agents[0]])

        # Gymnasium Space Definitions
        self.observation_spaces: Dict[str, gym.Space] = {
            agent: spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self._obs_dim,),
                dtype=np.float32
            )
            for agent in self.possible_agents
        }

        if self.raw_world.config.continuous_actions:
            self.action_spaces: Dict[str, gym.Space] = {
                agent: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
                for agent in self.possible_agents
            }
        else:
            self.action_spaces: Dict[str, gym.Space] = {
                agent: spaces.Discrete(len(self.raw_world.action_vectors))
                for agent in self.possible_agents
            }

    def observation_space(self, agent: str) -> gym.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> gym.Space:
        return self.action_spaces[agent]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        self.agents = list(self.possible_agents)
        observations, infos = self.raw_world.reset(seed=seed)
        return observations, infos

    def step(
        self,
        actions: Dict[str, Any],
        comm_decisions: Optional[Dict[str, Any]] = None
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]]
    ]:
        observations, rewards, terminations, truncations, infos = self.raw_world.step(
            actions=actions,
            comm_decisions=comm_decisions
        )

        # Remove dead agents if any (in cooperative world, agents persist until episode end)
        if any(terminations.values()) or any(truncations.values()):
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def state(self) -> np.ndarray:
        """Returns the centralized global state for CTDE critic training."""
        return self.raw_world.get_global_state()

    def get_render_frame(self) -> Dict[str, Any]:
        """
        Produces a rich, visually detailed telemetry payload optimized
        for the PixiJS 2D canvas, including agent positions, velocity vectors,
        pulsing target status, obstacle trajectories, and communication links.
        """
        w = self.raw_world
        b = w.config.world_bounds

        # Helper to convert [-bounds, bounds] to normalized [0, 1] canvas coordinates
        def to_canvas(p: np.ndarray) -> Dict[str, float]:
            return {
                "x": float((p[0] + b) / (2.0 * b)),
                "y": float((p[1] + b) / (2.0 * b)),
            }

        agents_data = []
        for idx, (agent_id, agent) in enumerate(w.agents.items()):
            battery_val = max(18.0, 100.0 - (w.current_step * 0.004) - (float(idx) * 4.0))
            agents_data.append({
                "id": agent.id,
                "position": to_canvas(agent.pos),
                "raw_pos": [float(agent.pos[0]), float(agent.pos[1])],
                "velocity": [float(agent.vel[0]), float(agent.vel[1])],
                "heading": float(agent.heading),
                "speed": float(np.linalg.norm(agent.vel)),
                "lidar": w.compute_lidar(agent).tolist(),
                "battery": battery_val,
                "assigned_target": int(agent.assigned_target),
                "cargo_loaded": bool(agent.assigned_target % 2 == 1),
                "radius": float(agent.radius / (2.0 * b)),
                "collisions": {
                    "agents": list(agent.agent_collisions),
                    "obstacles": list(agent.obstacle_collisions),
                },
                "reward": float(agent.step_reward),
                "communication": {
                    "sent": agent.comm_sent,
                    "bytes": agent.comm_bytes,
                    "recipients": list(agent.comm_recipients),
                }
            })

        targets_data = []
        for target in w.targets:
            targets_data.append({
                "id": target.id,
                "position": to_canvas(target.pos),
                "radius": float(target.radius / (2.0 * b)),
                "is_covered": target.is_covered,
                "required_agents": target.required_agents,
                "occupying_agents": list(target.occupying_agents),
            })

        obstacles_data = []
        # Dynamic Obstacle 1: Modern Industrial Forklift (FL-01)
        forklift_phase = (w.current_step % 280) / 280.0
        norm_t1 = forklift_phase * 2.0 if forklift_phase <= 0.5 else (1.0 - forklift_phase) * 2.0
        f1_world_x = float(-0.45 + 0.90 * norm_t1)
        obstacles_data.append({
            "id": "forklift_01",
            "position": {"x": float((f1_world_x + b) / (2.0 * b)), "y": 0.50},
            "radius": float(0.045 / (2.0 * b)),
            "is_dynamic": True,
            "type": "forklift",
            "name": "FL-01",
        })

        # Static Obstacle 2: Staged Wooden Pallet Stack on Floor (Safely positioned away from Delivery 5)
        obstacles_data.append({
            "id": "pallet_stack_01",
            "position": {"x": 0.74, "y": 0.38},
            "radius": float(0.040 / (2.0 * b)),
            "is_dynamic": False,
            "type": "pallet_stack",
            "name": "PALLET STAGE 01",
        })

        # Static Obstacle 3: Dropped Shipping Box Obstacles in Inter-Aisle Corridors
        obstacles_data.append({
            "id": "dropped_box_01",
            "position": {"x": 0.32, "y": 0.42},
            "radius": float(0.025 / (2.0 * b)),
            "is_dynamic": False,
            "type": "dropped_box",
            "name": "DROPPED CARGO 01",
        })
        obstacles_data.append({
            "id": "dropped_box_02",
            "position": {"x": 0.72, "y": 0.62},
            "radius": float(0.025 / (2.0 * b)),
            "is_dynamic": False,
            "type": "dropped_box",
            "name": "DROPPED CARGO 02",
        })

        # Static Obstacle 4: Maintenance Caution Spill Cone
        obstacles_data.append({
            "id": "hazard_cone_01",
            "position": {"x": float((0.00 + b) / (2.0 * b)), "y": float((0.15 + b) / (2.0 * b))},
            "radius": float(0.035 / (2.0 * b)),
            "is_dynamic": False,
            "type": "hazard_cone",
            "name": "SAFETY CONE",
        })

        for obs in w.obstacles:
            obstacles_data.append({
                "id": f"obs_{obs.id}",
                "position": to_canvas(obs.pos),
                "radius": float(obs.radius / (2.0 * b)),
                "is_dynamic": obs.is_dynamic,
                "type": "bollard",
                "velocity": [float(obs.vel[0]), float(obs.vel[1])],
            })

        # Active communication links (rays between sender and receiver)
        comm_links = []
        for agent in w.agents.values():
            if agent.comm_sent and agent.comm_recipients:
                sender_pos = to_canvas(agent.pos)
                for rec_id in agent.comm_recipients:
                    if rec_id in w.agents:
                        receiver_pos = to_canvas(w.agents[rec_id].pos)
                        comm_links.append({
                            "sender": agent.id,
                            "receiver": rec_id,
                            "from": sender_pos,
                            "to": receiver_pos,
                            "bytes": agent.comm_bytes,
                        })

        return {
            "step": w.current_step,
            "max_steps": w.config.max_steps,
            "world_bounds": b,
            "all_targets_covered": all(t.is_covered for t in w.targets),
            "stats": {
                "total_collisions": w.total_collisions,
                "total_messages": w.total_messages,
                "total_bytes": w.total_bytes,
            },
            "agents": agents_data,
            "targets": targets_data,
            "obstacles": obstacles_data,
            "comm_links": comm_links,
        }

    def close(self):
        pass


class WarehouseParallelEnv(ParallelEnv):
    """
    PettingZoo ParallelEnv wrapper for the procedural, dynamic headless WarehouseEnv.
    Supports variable active robot counts up to `max_agents` with shared observation/action contracts.
    """

    metadata = {
        "render_modes": ["json"],
        "name": "procedural_warehouse_v2",
    }

    def __init__(
        self,
        config: Optional[WarehouseConfig] = None,
        reward_config: Optional[WarehouseRewardConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.raw_env = WarehouseEnv(config=config, reward_config=reward_config)
        self.render_mode = render_mode
        self.possible_agents = list(self.raw_env.possible_agents)
        self.agents = list(self.possible_agents)

        obs_dim = self.raw_env.observation_dim
        self.observation_spaces: Dict[str, gym.Space] = {
            aid: spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            for aid in self.possible_agents
        }
        if self.raw_env.config.continuous_actions:
            self.action_spaces: Dict[str, gym.Space] = {
                aid: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
                for aid in self.possible_agents
            }
        else:
            self.action_spaces: Dict[str, gym.Space] = {
                aid: spaces.Discrete(len(self.raw_env.discrete_action_vectors))
                for aid in self.possible_agents
            }

    def observation_space(self, agent: str) -> gym.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> gym.Space:
        return self.action_spaces[agent]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        obs, infos = self.raw_env.reset(seed=seed, options=options)
        self.agents = list(self.raw_env.active_agent_ids)
        return obs, infos

    def step(
        self,
        actions: Dict[str, Any],
        comm_decisions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        obs, rewards, terms, truncs, infos = self.raw_env.step(actions=actions, comm_decisions=comm_decisions)
        if any(terms.values()) or any(truncs.values()):
            self.agents = []
        return obs, rewards, terms, truncs, infos

    def state(self) -> np.ndarray:
        return self.raw_env.get_global_state()

    def agent_mask(self) -> np.ndarray:
        return self.raw_env.get_agent_mask()

    def close(self) -> None:
        pass


class VectorizedWarehouseEnv:
    """
    Synchronous multi-environment headless runner for fast MARL rollout collection.
    Pads observations/actions/rewards/masks to `max_agents` so variable fleet sizes
    can be batched cleanly across parallel environments.
    """

    def __init__(
        self,
        num_envs: int = 4,
        config: Optional[WarehouseConfig] = None,
        reward_config: Optional[WarehouseRewardConfig] = None,
    ):
        self.num_envs = max(int(num_envs), 1)
        self.base_config = config or WarehouseConfig()
        self.reward_config = reward_config or WarehouseRewardConfig()
        self.envs = [WarehouseEnv(config=self.base_config, reward_config=self.reward_config) for _ in range(self.num_envs)]
        self.max_agents = self.base_config.max_agents
        self.obs_dim = self.envs[0].observation_dim
        self.state_dim = self.envs[0].state_dim
        self.continuous = self.base_config.continuous_actions

    def reset(self, base_seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        obs_batch = np.zeros((self.num_envs, self.max_agents, self.obs_dim), dtype=np.float32)
        state_batch = np.zeros((self.num_envs, self.state_dim), dtype=np.float32)
        mask_batch = np.zeros((self.num_envs, self.max_agents), dtype=np.float32)
        infos_list: List[Dict[str, Any]] = []

        for e_idx, env in enumerate(self.envs):
            obs_dict, info_dict = env.reset(seed=base_seed + e_idx * 97)
            mask = env.get_agent_mask()
            mask_batch[e_idx] = mask
            state_batch[e_idx] = env.get_global_state()
            for aid, o in obs_dict.items():
                slot = env.robots[aid].slot_idx
                obs_batch[e_idx, slot] = o
            infos_list.append(info_dict)

        return obs_batch, state_batch, mask_batch, infos_list

    def step(
        self,
        actions_batch: np.ndarray,
        comm_decisions_list: Optional[List[Dict[str, Any]]] = None,
        auto_reset: bool = True,
        reset_seed_base: int = 10000,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        obs_batch = np.zeros((self.num_envs, self.max_agents, self.obs_dim), dtype=np.float32)
        state_batch = np.zeros((self.num_envs, self.state_dim), dtype=np.float32)
        rewards_batch = np.zeros((self.num_envs, self.max_agents), dtype=np.float32)
        dones_batch = np.zeros((self.num_envs, self.max_agents), dtype=np.float32)
        masks_batch = np.zeros((self.num_envs, self.max_agents), dtype=np.float32)
        infos_list: List[Dict[str, Any]] = []

        for e_idx, env in enumerate(self.envs):
            act_dict = {}
            for aid in env.active_agent_ids:
                slot = env.robots[aid].slot_idx
                act_dict[aid] = actions_batch[e_idx, slot]
            c_dec = comm_decisions_list[e_idx] if comm_decisions_list is not None else None
            obs_d, rew_d, term_d, trunc_d, info_d = env.step(act_dict, c_dec)

            done_env = any(term_d.values()) or any(trunc_d.values())
            for aid in env.active_agent_ids:
                slot = env.robots[aid].slot_idx
                rewards_batch[e_idx, slot] = rew_d[aid]
                dones_batch[e_idx, slot] = 1.0 if (term_d[aid] or trunc_d[aid]) else 0.0

            if done_env and auto_reset:
                info_d["_episode_metrics"] = env.get_episode_metrics()
                info_d["_terminal_obs"] = obs_d
                info_d["_terminal_state"] = env.get_global_state()
                obs_d, reset_info = env.reset(seed=reset_seed_base + env.episode_idx * 131 + e_idx)
                info_d["_reset_infos"] = reset_info

            masks_batch[e_idx] = env.get_agent_mask()
            state_batch[e_idx] = env.get_global_state()
            for aid, o in obs_d.items():
                slot = env.robots[aid].slot_idx
                obs_batch[e_idx, slot] = o
            infos_list.append(info_d)

        return obs_batch, state_batch, rewards_batch, dones_batch, masks_batch, infos_list
