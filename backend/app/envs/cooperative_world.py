"""
Cooperative 2D Multi-Agent Simulation Environment.
Warehouse kinematics with PettingZoo ParallelEnv standard, discrete lane navigation,
adaptive communication gating, dynamic obstacles, and strict collision tracking.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Set
import numpy as np


@dataclass
class RewardConfig:
    target_coverage_reward: float = 5.0
    all_targets_covered_bonus: float = 20.0
    collision_penalty: float = 2.0
    step_cost: float = 0.02
    comm_msg_cost: float = 0.01
    comm_byte_cost: float = 0.0005
    distance_shaping_weight: float = 0.3


@dataclass
class WorldConfig:
    num_agents: int = 3
    num_targets: int = 3
    num_obstacles: int = 2
    num_dynamic_obstacles: int = 2
    dynamic_obstacle_speed: float = 0.02
    world_bounds: float = 1.0
    max_steps: int = 50000
    continuous_actions: bool = False
    agent_radius: float = 0.04
    target_radius: float = 0.05
    obstacle_radius: float = 0.05
    max_agent_speed: float = 0.035
    lidar_num_rays: int = 8
    lidar_range: float = 0.4
    coop_target_agents: int = 1


@dataclass
class AgentState:
    id: str
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    max_speed: float
    heading: float = 0.0
    assigned_target: int = 0
    comm_sent: bool = False
    comm_bytes: int = 0
    comm_recipients: List[str] = field(default_factory=list)
    step_reward: float = 0.0
    agent_collisions: List[str] = field(default_factory=list)
    obstacle_collisions: List[int] = field(default_factory=list)
    last_obs: Optional[np.ndarray] = None


@dataclass
class TargetState:
    id: int
    pos: np.ndarray
    radius: float
    required_agents: int
    occupying_agents: Set[str] = field(default_factory=set)
    is_covered: bool = False
    name: str = ""


@dataclass
class ObstacleState:
    id: int
    pos: np.ndarray
    radius: float
    is_dynamic: bool = False
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))


class CooperativeWorld2D:
    """Warehouse simulation environment with collision avoidance and distributed targets."""

    def __init__(self, config: Optional[WorldConfig] = None, reward_config: Optional[RewardConfig] = None):
        self.config = config or WorldConfig()
        self.reward_config = reward_config or RewardConfig()
        self.rng = np.random.default_rng(42)

        self.agents: Dict[str, AgentState] = {}
        self.targets: List[TargetState] = []
        self.obstacles: List[ObstacleState] = []

        self.current_step: int = 0
        self.total_collisions: int = 0
        self.total_messages: int = 0
        self.total_bytes: int = 0
        self.completed_tasks: int = 0

        self.action_vectors = np.array([
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
        ], dtype=np.float32)

        # Comprehensive logistics stations across expanded mega-warehouse
        self.bay_locations = [
            np.array([-0.60, -0.60], dtype=np.float32),  # Station 0: RACK A-01
            np.array([-0.60, 0.00], dtype=np.float32),   # Station 1: RACK B-02
            np.array([0.00, -0.60], dtype=np.float32),   # Station 2: RACK C-01
            np.array([0.60, -0.60], dtype=np.float32),   # Station 3: RACK D-02
            np.array([0.60, 0.00], dtype=np.float32),    # Station 4: RACK E-01
            np.array([-0.60, 0.65], dtype=np.float32),   # Station 5: DOCK 01 (OUTBOUND)
            np.array([0.00, 0.65], dtype=np.float32),    # Station 6: DOCK 02 (SORTING)
            np.array([0.60, 0.65], dtype=np.float32),    # Station 7: DOCK 03 (DISPATCH)
        ]

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.total_collisions = 0
        self.total_messages = 0
        self.total_bytes = 0

        # Obstacles: Stationary + Dynamic
        self.obstacles = []
        obs_id = 0
        # Stationary safe open-aisle corridor locations (well clear of all loading/delivery stations)
        safe_corridor_positions = [
            np.array([-0.36, -0.16], dtype=np.float32),
            np.array([0.44, 0.24], dtype=np.float32),
            np.array([-0.16, 0.36], dtype=np.float32),
            np.array([0.24, -0.36], dtype=np.float32),
        ]
        for i in range(self.config.num_obstacles):
            pos = safe_corridor_positions[i % len(safe_corridor_positions)]
            self.obstacles.append(ObstacleState(
                id=obs_id,
                pos=pos,
                radius=self.config.obstacle_radius,
                is_dynamic=False,
                vel=np.zeros(2, dtype=np.float32)
            ))
            obs_id += 1

        # Dynamic obstacles
        for i in range(self.config.num_dynamic_obstacles):
            pos = np.array([-0.2 + 0.4 * (i % 2), 0.0], dtype=np.float32)
            vel = np.array([self.config.dynamic_obstacle_speed, 0.0], dtype=np.float32)
            self.obstacles.append(ObstacleState(
                id=obs_id,
                pos=pos,
                radius=self.config.obstacle_radius,
                is_dynamic=True,
                vel=vel
            ))
            obs_id += 1

        # Targets
        self.targets = []
        station_names = [
            "RACK A-01",
            "RACK B-02",
            "RACK C-01",
            "RACK D-02",
            "RACK E-01",
            "DOCK 01",
            "DOCK 02",
            "DOCK 03",
        ]
        for i in range(self.config.num_targets):
            loc = self.bay_locations[i % len(self.bay_locations)].copy()
            self.targets.append(TargetState(
                id=i,
                pos=loc,
                radius=self.config.target_radius,
                required_agents=1,
                occupying_agents=set(),
                is_covered=False,
                name=station_names[i % len(station_names)]
            ))

        # Initial agent spawn positions separated along corners
        initial_spawns = [
            np.array([-0.50, -0.20], dtype=np.float32),
            np.array([0.50, -0.20], dtype=np.float32),
            np.array([0.50, 0.20], dtype=np.float32),
            np.array([-0.50, 0.20], dtype=np.float32),
        ]

        self.agents = {}
        for i in range(self.config.num_agents):
            agent_id = f"agent_{i}"
            init_pos = initial_spawns[i % len(initial_spawns)].copy()
            self.agents[agent_id] = AgentState(
                id=agent_id,
                pos=init_pos,
                vel=np.zeros(2, dtype=np.float32),
                radius=self.config.agent_radius,
                max_speed=self.config.max_agent_speed,
                assigned_target=i % len(self.targets)
            )

        observations: Dict[str, np.ndarray] = {}
        infos: Dict[str, Any] = {}
        for agent_id, agent in self.agents.items():
            obs = self._get_agent_observation(agent_id)
            agent.last_obs = obs.copy()
            observations[agent_id] = obs
            infos[agent_id] = {
                "pos": agent.pos.copy(),
                "vel": agent.vel.copy(),
                "heading": agent.heading,
                "delta_obs": 0.0,
                "agent_collisions": [],
                "obstacle_collisions": [],
                "comm_sent": False,
                "comm_recipients": [],
                "comm_bytes": 0,
                "all_targets_covered": False,
                "current_step": 0,
            }

        return observations, infos

    def step(self, actions: Dict[str, Any], comm_decisions: Optional[Dict[str, Any]] = None) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any]
    ]:
        self.current_step += 1

        for agent in self.agents.values():
            agent.agent_collisions.clear()
            agent.obstacle_collisions.clear()
            agent.comm_sent = False
            agent.comm_bytes = 0
            agent.comm_recipients.clear()

        # Update dynamic obstacles
        b = self.config.world_bounds
        for obs in self.obstacles:
            if obs.is_dynamic:
                obs.pos += obs.vel
                for dim in (0, 1):
                    if obs.pos[dim] > b - obs.radius:
                        obs.pos[dim] = b - obs.radius
                        obs.vel[dim] *= -1.0
                    elif obs.pos[dim] < -b + obs.radius:
                        obs.pos[dim] = -b + obs.radius
                        obs.vel[dim] *= -1.0

        # Update agent kinematics
        for agent_id, agent in self.agents.items():
            action = actions.get(agent_id, 0)
            if isinstance(action, (list, tuple, np.ndarray)) and len(action) == 2:
                act_vec = np.array(action, dtype=np.float32)
                norm = np.linalg.norm(act_vec)
                if norm > 1.0:
                    act_vec = act_vec / norm
            else:
                act_idx = int(action) if 0 <= int(action) < len(self.action_vectors) else 0
                act_vec = self.action_vectors[act_idx]

            target_vel = act_vec * agent.max_speed
            agent.vel = 0.70 * agent.vel + 0.30 * target_vel
            agent.pos += agent.vel

            if np.linalg.norm(agent.vel) > 0.001:
                agent.heading = float(np.arctan2(agent.vel[1], agent.vel[0]))

            limit = b - agent.radius
            agent.pos = np.clip(agent.pos, -limit, limit)

        # Detect collisions between agents
        agent_list = list(self.agents.values())
        for i in range(len(agent_list)):
            for j in range(i + 1, len(agent_list)):
                a1 = agent_list[i]
                a2 = agent_list[j]
                dist = np.linalg.norm(a1.pos - a2.pos)
                if dist < (a1.radius + a2.radius):
                    a1.agent_collisions.append(a2.id)
                    a2.agent_collisions.append(a1.id)
                    self.total_collisions += 1

        # Detect collisions with obstacles
        for agent in self.agents.values():
            for obs in self.obstacles:
                dist = np.linalg.norm(agent.pos - obs.pos)
                if dist < (agent.radius + obs.radius):
                    agent.obstacle_collisions.append(obs.id)
                    self.total_collisions += 1

        # Communication decisions
        if comm_decisions:
            for agent_id, comm_info in comm_decisions.items():
                if agent_id in self.agents and comm_info.get("send", False):
                    agent = self.agents[agent_id]
                    agent.comm_sent = True
                    recipients = comm_info.get("recipients", [])
                    bytes_sent = comm_info.get("bytes", 16)
                    agent.comm_recipients = recipients
                    agent.comm_bytes = bytes_sent
                    self.total_messages += len(recipients)
                    self.total_bytes += bytes_sent * len(recipients)

        # Check target coverage
        covered_agents: Set[str] = set()
        for target in self.targets:
            target.occupying_agents.clear()
            for agent in self.agents.values():
                dist = np.linalg.norm(agent.pos - target.pos)
                if dist <= (target.radius + agent.radius):
                    target.occupying_agents.add(agent.id)
                    covered_agents.add(agent.id)
            target.is_covered = len(target.occupying_agents) >= target.required_agents

        all_covered = len(self.targets) > 0 and all(t.is_covered for t in self.targets)

        # Compute rewards and assemble returns
        observations: Dict[str, np.ndarray] = {}
        rewards: Dict[str, float] = {}
        infos: Dict[str, Any] = {}

        for agent_id, agent in self.agents.items():
            obs = self._get_agent_observation(agent_id)
            delta_obs = 0.0
            if agent.last_obs is not None:
                delta_obs = float(np.linalg.norm(obs - agent.last_obs))
            agent.last_obs = obs.copy()
            observations[agent_id] = obs

            # Base step cost
            reward = -self.reward_config.step_cost

            # Collision penalties
            num_colls = len(agent.agent_collisions) + len(agent.obstacle_collisions)
            if num_colls > 0:
                reward -= self.reward_config.collision_penalty * num_colls

            # Communication penalties
            if agent.comm_sent:
                reward -= self.reward_config.comm_msg_cost * len(agent.comm_recipients)
                reward -= self.reward_config.comm_byte_cost * agent.comm_bytes

            # Target coverage bonuses
            if agent_id in covered_agents:
                reward += self.reward_config.target_coverage_reward

            if all_covered:
                reward += self.reward_config.all_targets_covered_bonus

            agent.step_reward = reward
            rewards[agent_id] = float(reward)

            infos[agent_id] = {
                "pos": agent.pos.copy(),
                "vel": agent.vel.copy(),
                "heading": agent.heading,
                "delta_obs": delta_obs,
                "agent_collisions": list(agent.agent_collisions),
                "obstacle_collisions": list(agent.obstacle_collisions),
                "comm_sent": agent.comm_sent,
                "comm_recipients": list(agent.comm_recipients),
                "comm_bytes": agent.comm_bytes,
                "all_targets_covered": all_covered,
                "current_step": self.current_step,
            }

        terminations = {agent_id: all_covered for agent_id in self.agents}
        truncations = {agent_id: self.current_step >= self.config.max_steps for agent_id in self.agents}

        return observations, rewards, terminations, truncations, infos

    def _get_agent_observation(self, agent_id: str) -> np.ndarray:
        agent = self.agents[agent_id]
        obs_parts: List[np.ndarray] = []
        obs_parts.append(agent.vel.astype(np.float32) / self.config.max_agent_speed)
        obs_parts.append(agent.pos.astype(np.float32) / self.config.world_bounds)

        for target in self.targets:
            rel_pos = (target.pos - agent.pos) / (2.0 * self.config.world_bounds)
            obs_parts.append(rel_pos.astype(np.float32))

        other_agents = [other for other_id, other in self.agents.items() if other_id != agent_id]
        for other in other_agents:
            rel_agent = (other.pos - agent.pos) / (2.0 * self.config.world_bounds)
            obs_parts.append(rel_agent.astype(np.float32))

        # Obstacles observation: nearest obstacle relative position (2) + velocity (2)
        if self.obstacles:
            nearest_obs = min(
                self.obstacles,
                key=lambda o: float(np.linalg.norm(o.pos - agent.pos))
            )
            rel_obs = (nearest_obs.pos - agent.pos) / (2.0 * self.config.world_bounds)
            obs_speed_scale = max(self.config.dynamic_obstacle_speed, 1e-6)
            rel_obs_vel = (nearest_obs.vel / obs_speed_scale) if nearest_obs.is_dynamic else np.zeros(2, dtype=np.float32)
            obs_parts.append(np.clip(rel_obs, -1.0, 1.0).astype(np.float32))
            obs_parts.append(np.clip(rel_obs_vel, -1.0, 1.0).astype(np.float32))
        else:
            obs_parts.append(np.zeros(4, dtype=np.float32))

        # True 8-ray geometric LiDAR scan (normalized [0, 1] across lidar_range)
        lidar_readings = self.compute_lidar(agent)
        obs_parts.append(lidar_readings)

        if other_agents:
            min_mate_dist = min(np.linalg.norm(agent.pos - other.pos) for other in other_agents)
            collision_warning = 1.0 if min_mate_dist < (2.5 * agent.radius) else 0.0
        else:
            min_mate_dist = 2.0
            collision_warning = 0.0

        min_lidar_dist = float(np.min(lidar_readings)) if len(lidar_readings) > 0 else 1.0
        coord_features = np.array([
            min_mate_dist / (2.0 * self.config.world_bounds),
            collision_warning,
            min_lidar_dist
        ], dtype=np.float32)
        obs_parts.append(coord_features)

        return np.concatenate(obs_parts)

    @staticmethod
    def _ray_circle_intersect(
        origin: np.ndarray,
        direction: np.ndarray,
        center: np.ndarray,
        radius: float,
        max_range: float
    ) -> float:
        """Returns exact distance along unit ray to circle surface, or max_range if no hit."""
        oc = origin - center
        c_coef = float(np.dot(oc, oc) - radius * radius)
        if c_coef <= 0.0:
            return 0.0
        b_coef = float(np.dot(oc, direction))
        disc = b_coef * b_coef - c_coef
        if disc < 0.0:
            return max_range
        t = -b_coef - float(np.sqrt(disc))
        if 0.0 <= t < max_range:
            return t
        return max_range

    def compute_lidar(self, agent: AgentState) -> np.ndarray:
        """
        Casts `lidar_num_rays` evenly spaced rays in the agent's local frame (360 deg)
        against warehouse walls, all obstacles, and peer agents.
        Returns normalized distances in [0.0, 1.0].
        """
        num_rays = max(int(self.config.lidar_num_rays), 1)
        max_range = float(self.config.lidar_range)
        bounds = float(self.config.world_bounds)
        origin = agent.pos

        angles = agent.heading + np.linspace(0.0, 2.0 * np.pi, num_rays, endpoint=False)
        readings = np.ones(num_rays, dtype=np.float32)

        for idx, angle in enumerate(angles):
            dx = float(np.cos(angle))
            dy = float(np.sin(angle))
            direction = np.array([dx, dy], dtype=np.float32)
            min_dist = max_range

            # 1. Warehouse perimeter walls (x = +/- bounds, y = +/- bounds)
            if dx > 1e-8:
                t_wall = (bounds - float(origin[0])) / dx
                if 0.0 <= t_wall < min_dist:
                    min_dist = t_wall
            elif dx < -1e-8:
                t_wall = (-bounds - float(origin[0])) / dx
                if 0.0 <= t_wall < min_dist:
                    min_dist = t_wall

            if dy > 1e-8:
                t_wall = (bounds - float(origin[1])) / dy
                if 0.0 <= t_wall < min_dist:
                    min_dist = t_wall
            elif dy < -1e-8:
                t_wall = (-bounds - float(origin[1])) / dy
                if 0.0 <= t_wall < min_dist:
                    min_dist = t_wall

            # 2. Static & dynamic obstacles
            for obs in self.obstacles:
                t_obs = self._ray_circle_intersect(origin, direction, obs.pos, obs.radius, min_dist)
                if t_obs < min_dist:
                    min_dist = t_obs

            # 3. Peer agents
            for other_id, other in self.agents.items():
                if other_id == agent.id:
                    continue
                t_agent = self._ray_circle_intersect(origin, direction, other.pos, other.radius, min_dist)
                if t_agent < min_dist:
                    min_dist = t_agent

            readings[idx] = np.clip(min_dist / max_range, 0.0, 1.0)

        return readings

    def get_global_state(self) -> np.ndarray:
        state_parts: List[np.ndarray] = []
        for agent in self.agents.values():
            state_parts.append(agent.pos)
            state_parts.append(agent.vel)
        for target in self.targets:
            state_parts.append(target.pos)
            state_parts.append(np.array([1.0 if target.is_covered else 0.0], dtype=np.float32))
        for obs in self.obstacles:
            state_parts.append(obs.pos)
            state_parts.append(obs.vel if obs.is_dynamic else np.zeros(2, dtype=np.float32))
        return np.concatenate(state_parts).astype(np.float32)

    @property
    def observation_dim(self) -> int:
        return 4 + (self.config.num_targets * 2) + ((self.config.num_agents - 1) * 2) + 4 + self.config.lidar_num_rays + 3

    @property
    def global_state_dim(self) -> int:
        return (self.config.num_agents * 4) + (self.config.num_targets * 3) + (len(self.obstacles) * 4)
