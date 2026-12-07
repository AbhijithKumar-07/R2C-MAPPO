"""
Headless Dynamic Continuous-Control Multi-Agent Warehouse Environment.
Decoupled completely from FastAPI, SQLAlchemy, and WebSockets.
Supports procedural layout generation, dynamic operational events, variable fleet sizes,
continuous/discrete actions, strict decentralized observations, and separated reward logging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.app.envs.geometry import RackBlock, WarehouseLayout
from backend.app.envs.layout_generator import (
    LayoutConfig,
    ProceduralLayoutGenerator,
    TRAIN_LAYOUT_SEEDS,
)
from backend.app.envs.sensors import (
    build_local_observation,
    compute_lidar,
    compute_pairwise_ttc,
    global_state_dim,
    local_obs_dim,
)
from backend.app.envs.task_generator import TaskManager
from backend.app.envs.traffic import TrafficManager


@dataclass
class WarehouseRewardConfig:
    """Explicit separated reward weights for task, safety, efficiency, and comm costs."""
    progress_weight: float = 5.0
    pickup_reward: float = 4.0
    delivery_reward: float = 10.0
    on_time_bonus: float = 2.0
    collision_penalty: float = 0.25
    near_miss_penalty: float = 0.02
    step_cost: float = 0.01
    idle_penalty: float = 0.01
    comm_msg_cost: float = 0.01
    comm_byte_cost: float = 0.0001


@dataclass
class WarehouseConfig:
    """Configuration for the headless dynamic procedural warehouse simulator."""
    num_agents: int = 4
    max_agents: int = 8
    active_robot_counts: Optional[List[int]] = None  # If provided, samples active N per reset
    layout_mode: str = "procedural"  # "procedural" | "fixed_seed"
    layout_preset: str = "medium"
    layout_seed: int = 1001
    vary_layout_each_episode: bool = True
    seed_pool: Optional[List[int]] = None
    max_steps: int = 150
    dt: float = 0.05  # 20 Hz physics step duration (50 ms per step)
    continuous_actions: bool = True
    agent_radius: float = 0.04
    max_agent_speed: float = 0.055
    sensor_range: float = 0.65
    lidar_num_rays: int = 8
    lidar_range: float = 0.45
    max_obs_neighbors: int = 3
    num_static_obstacles: int = 2
    obstacle_radius: float = 0.04
    num_forklifts: int = 2
    forklift_speed: float = 0.022
    enable_closures: bool = True
    load_steps: int = 2
    unload_steps: int = 2
    order_arrival_prob: float = 0.08
    battery_drain_per_step: float = 0.03
    enable_battery: bool = False


@dataclass
class RobotState:
    id: str
    slot_idx: int
    active: bool
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    max_speed: float
    heading: float = 0.0
    battery: float = 100.0
    prev_goal_dist: float = 0.0
    idle_steps: int = 0
    comm_sent: bool = False
    comm_bytes: int = 0
    comm_recipients: List[str] = field(default_factory=list)
    agent_collisions: List[str] = field(default_factory=list)
    obstacle_collisions: List[str] = field(default_factory=list)
    rack_collisions: List[str] = field(default_factory=list)
    near_misses: int = 0
    step_reward: float = 0.0
    last_obs: Optional[np.ndarray] = None
    lidar: np.ndarray = field(default_factory=lambda: np.ones(8, dtype=np.float32))
    planned_waypoints: List[np.ndarray] = field(default_factory=list)


class WarehouseEnv:
    """
    Pure Python headless multi-agent warehouse simulation environment.
    Designed for fast RL rollouts, deterministic replay, variable fleet sizes,
    procedural layouts, and realistic dynamic events.
    """

    def __init__(
        self,
        config: Optional[WarehouseConfig] = None,
        reward_config: Optional[WarehouseRewardConfig] = None,
    ):
        self.config = config or WarehouseConfig()
        self.reward_config = reward_config or WarehouseRewardConfig()
        self.rng = np.random.default_rng(self.config.layout_seed)

        self.layout_config = LayoutConfig.from_preset(
            self.config.layout_preset,
            max_agents=max(self.config.max_agents, self.config.num_agents),
        )
        self.layout_config.agent_radius = self.config.agent_radius
        self.layout_generator = ProceduralLayoutGenerator(self.layout_config)

        self.traffic_manager = TrafficManager(
            num_forklifts=self.config.num_forklifts,
            forklift_speed=self.config.forklift_speed,
            enable_closures=self.config.enable_closures,
        )
        self.task_manager = TaskManager(
            load_steps=self.config.load_steps,
            unload_steps=self.config.unload_steps,
            order_arrival_prob=self.config.order_arrival_prob,
        )

        self.discrete_action_vectors = np.array(
            [
                [0.0, 0.0],
                [-1.0, 0.0],
                [1.0, 0.0],
                [0.0, -1.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )

        self.layout: Optional[WarehouseLayout] = None
        self.robots: Dict[str, RobotState] = {}
        self.static_obstacles: List[Tuple[str, np.ndarray, float]] = []
        self.active_agent_ids: List[str] = []
        self.current_step: int = 0
        self.episode_idx: int = 0

        # Episode metrics
        self.total_collisions: int = 0
        self.total_near_misses: int = 0
        self.deadlock_steps: int = 0
        self.total_attempted_messages: int = 0
        self.total_attempted_bytes: int = 0
        self.min_inter_robot_dist: float = float("inf")
        self.reward_breakdown: Dict[str, float] = {
            "task_reward": 0.0,
            "safety_penalty": 0.0,
            "efficiency_penalty": 0.0,
            "comm_cost": 0.0,
        }

    @property
    def observation_dim(self) -> int:
        return local_obs_dim(self.config.lidar_num_rays, self.config.max_obs_neighbors)

    @property
    def state_dim(self) -> int:
        return global_state_dim(self.config.max_agents, max_hazards=4)

    @property
    def max_agents(self) -> int:
        return self.config.max_agents

    @property
    def possible_agents(self) -> List[str]:
        return [f"agent_{i}" for i in range(self.config.max_agents)]

    def get_agent_mask(self) -> np.ndarray:
        mask = np.zeros(self.config.max_agents, dtype=np.float32)
        for aid in self.active_agent_ids:
            mask[self.robots[aid].slot_idx] = 1.0
        return mask

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        options = options or {}
        self.episode_idx += 1
        self.current_step = 0
        self.total_collisions = 0
        self.total_near_misses = 0
        self.deadlock_steps = 0
        self.total_attempted_messages = 0
        self.total_attempted_bytes = 0
        self.min_inter_robot_dist = float("inf")
        self.reward_breakdown = {
            "task_reward": 0.0,
            "safety_penalty": 0.0,
            "efficiency_penalty": 0.0,
            "comm_cost": 0.0,
        }

        # Determine active fleet size N <= max_agents
        if "num_agents" in options:
            n_active = int(options["num_agents"])
        elif self.config.active_robot_counts:
            n_active = int(self.rng.choice(self.config.active_robot_counts))
        else:
            n_active = self.config.num_agents
        n_active = max(1, min(n_active, self.config.max_agents))

        # Determine layout seed
        if "layout" in options and isinstance(options["layout"], WarehouseLayout):
            self.layout = options["layout"]
        else:
            if "layout_seed" in options:
                l_seed = int(options["layout_seed"])
            elif self.config.vary_layout_each_episode and self.config.layout_mode == "procedural":
                pool = self.config.seed_pool or TRAIN_LAYOUT_SEEDS
                l_seed = int(pool[int(self.rng.integers(0, len(pool)))])
            else:
                l_seed = self.config.layout_seed
            self.layout = self.layout_generator.generate(l_seed)

        # Static floor obstacles from layout obstacle_spawns
        self.static_obstacles = []
        for idx in range(min(self.config.num_static_obstacles, len(self.layout.obstacle_spawns))):
            self.static_obstacles.append(
                (f"static_obs_{idx}", self.layout.obstacle_spawns[idx].copy(), self.config.obstacle_radius)
            )

        # Traffic & dynamic hazards
        self.traffic_manager.reset(
            self.layout,
            self.rng,
            max_steps=self.config.max_steps,
            static_obstacles=self.static_obstacles,
        )

        # Initialize robots at validated spawns (also avoiding forklift initial positions)
        self.robots = {}
        self.active_agent_ids = [f"agent_{i}" for i in range(n_active)]
        fl_positions = [fl.pos for fl in self.traffic_manager.forklifts]
        spawn_indices = sorted(
            range(len(self.layout.spawns)),
            key=lambda idx: min(
                (float(np.linalg.norm(self.layout.spawns[idx] - fp)) for fp in fl_positions),
                default=1.0,
            ),
            reverse=True,
        )

        for i in range(n_active):
            aid = f"agent_{i}"
            sp = self.layout.spawns[spawn_indices[i % len(spawn_indices)]].copy()
            heading = float(self.rng.uniform(-np.pi, np.pi))
            self.robots[aid] = RobotState(
                id=aid,
                slot_idx=i,
                active=True,
                pos=sp,
                vel=np.zeros(2, dtype=np.float32),
                radius=self.config.agent_radius,
                max_speed=self.config.max_agent_speed,
                heading=heading,
            )

        # Initialize tasks
        self.task_manager.reset(self.layout, self.active_agent_ids, self.rng)
        for aid, rob in self.robots.items():
            order = self.task_manager.agent_orders[aid]
            rob.prev_goal_dist = self._geodesic_dist(rob.pos, order.current_target_pos, [])

        observations, infos = self._collect_observations_and_infos(
            per_agent_reward_terms={aid: {} for aid in self.active_agent_ids}
        )
        return observations, infos

    def step(
        self,
        actions: Dict[str, Any],
        comm_decisions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any],
    ]:
        assert self.layout is not None, "Call reset() before step()."
        self.current_step += 1

        # Clear per-step flags
        for rob in self.robots.values():
            rob.agent_collisions.clear()
            rob.obstacle_collisions.clear()
            rob.rack_collisions.clear()
            rob.near_misses = 0
            rob.comm_sent = False
            rob.comm_bytes = 0
            rob.comm_recipients.clear()

        # 1. Step traffic (forklifts and temporary closures with obstacle/wall/peer awareness)
        robot_snapshot = [
            (self.robots[aid].pos.copy(), self.robots[aid].radius, float(np.linalg.norm(self.robots[aid].vel)))
            for aid in self.active_agent_ids
        ]
        self.traffic_manager.step(
            self.current_step,
            self.rng,
            layout=self.layout,
            static_obstacles=self.static_obstacles,
            robot_positions=robot_snapshot,
        )
        closure_blocks = self.traffic_manager.active_closure_blocks()

        # 2. Step agent kinematics + wall/rack collision resolution
        hw, hh = self.layout.half_w, self.layout.half_h
        for aid in self.active_agent_ids:
            rob = self.robots[aid]
            order = self.task_manager.agent_orders.get(aid)
            is_loading = order is not None and order.phase in ("LOADING", "UNLOADING")

            if is_loading:
                act_vec = np.zeros(2, dtype=np.float32)
            else:
                act = actions.get(aid, np.zeros(2, dtype=np.float32))
                if isinstance(act, (list, tuple, np.ndarray)) and len(act) == 2:
                    act_vec = np.asarray(act, dtype=np.float32)
                    norm = float(np.linalg.norm(act_vec))
                    if norm > 1.0:
                        act_vec = act_vec / norm
                else:
                    idx = int(act) if 0 <= int(act) < len(self.discrete_action_vectors) else 0
                    act_vec = self.discrete_action_vectors[idx]

            target_vel = act_vec * rob.max_speed
            rob.vel = 0.55 * rob.vel + 0.45 * target_vel
            rob.pos = rob.pos + rob.vel

            speed = float(np.linalg.norm(rob.vel))
            if speed > 1e-3:
                rob.heading = float(np.arctan2(rob.vel[1], rob.vel[0]))

            # Wall clamp
            rob.pos[0] = float(np.clip(rob.pos[0], -hw + rob.radius, hw - rob.radius))
            rob.pos[1] = float(np.clip(rob.pos[1], -hh + rob.radius, hh - rob.radius))

            # Rack and closure collision resolution
            for box in list(self.layout.racks) + closure_blocks:
                new_pos, hit = box.resolve_circle(rob.pos, rob.radius)
                if hit:
                    rob.pos = new_pos
                    rob.vel = rob.vel * 0.25
                    rob.rack_collisions.append(box.id)
                    self.total_collisions += 1

            # Deadlock & battery tracking
            if not is_loading and speed < 0.002:
                rob.idle_steps += 1
                if rob.idle_steps >= 12:
                    self.deadlock_steps += 1
            else:
                rob.idle_steps = 0

            if self.config.enable_battery:
                rob.battery = max(5.0, rob.battery - self.config.battery_drain_per_step)
                for chg in self.layout.charging_stations:
                    if float(np.linalg.norm(rob.pos - chg.pos)) <= chg.radius + rob.radius:
                        rob.battery = min(100.0, rob.battery + 1.5)

        # 3. Pairwise robot-robot collisions & near-misses
        for i in range(len(self.active_agent_ids)):
            r1 = self.robots[self.active_agent_ids[i]]
            for j in range(i + 1, len(self.active_agent_ids)):
                r2 = self.robots[self.active_agent_ids[j]]
                diff = r1.pos - r2.pos
                dist = float(np.linalg.norm(diff))
                self.min_inter_robot_dist = min(self.min_inter_robot_dist, dist)
                min_sep = r1.radius + r2.radius
                if dist < min_sep:
                    r1.agent_collisions.append(r2.id)
                    r2.agent_collisions.append(r1.id)
                    self.total_collisions += 1
                    # Elastic push-apart so robots don't permanently overlap
                    push = (diff / (dist + 1e-8)) * (min_sep - dist) * 0.5
                    r1.pos = r1.pos + push
                    r2.pos = r2.pos - push
                else:
                    _, ttc, _ = compute_pairwise_ttc(r2.pos - r1.pos, r2.vel - r1.vel, min_sep, horizon=15.0)
                    if dist < min_sep * 1.8 or ttc < 2.0:
                        r1.near_misses += 1
                        r2.near_misses += 1
                        self.total_near_misses += 1

        # 4. Robot-obstacle & robot-forklift collision accounting
        hazards = self._all_circle_hazards()
        for aid in self.active_agent_ids:
            rob = self.robots[aid]
            for h_id, h_pos, _, h_rad in hazards:
                dist = float(np.linalg.norm(rob.pos - h_pos))
                if dist < rob.radius + h_rad:
                    rob.obstacle_collisions.append(h_id)
                    self.total_collisions += 1
                elif dist < (rob.radius + h_rad) * 1.6:
                    rob.near_misses += 1
                    self.total_near_misses += 1

        # 4b. Multi-pass rigid-body non-penetration projection so robots never stay inside
        # static obstacles, forklifts, peers, racks, closures, or perimeter boundaries.
        all_boxes = list(self.layout.racks) + closure_blocks
        for _ in range(3):
            for aid in self.active_agent_ids:
                rob = self.robots[aid]
                for _, h_pos, _, h_rad in hazards:
                    diff = rob.pos - h_pos
                    dist = float(np.linalg.norm(diff))
                    min_sep = rob.radius + h_rad + 0.002
                    if dist < min_sep:
                        if dist > 1e-6:
                            normal = diff / dist
                        else:
                            angle = rob.heading + np.pi * 0.5
                            normal = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
                        rob.pos = (h_pos + normal * min_sep).astype(np.float32)
                        inward = float(np.dot(rob.vel, -normal))
                        if inward > 0.0:
                            rob.vel = (rob.vel + normal * inward * 1.1).astype(np.float32) * 0.5

            for i in range(len(self.active_agent_ids)):
                r1 = self.robots[self.active_agent_ids[i]]
                for j in range(i + 1, len(self.active_agent_ids)):
                    r2 = self.robots[self.active_agent_ids[j]]
                    diff = r1.pos - r2.pos
                    dist = float(np.linalg.norm(diff))
                    min_sep = r1.radius + r2.radius + 0.001
                    if dist < min_sep:
                        normal = diff / (dist + 1e-8) if dist > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)
                        push = normal * (min_sep - dist) * 0.5
                        r1.pos = (r1.pos + push).astype(np.float32)
                        r2.pos = (r2.pos - push).astype(np.float32)

            for aid in self.active_agent_ids:
                rob = self.robots[aid]
                rob.pos[0] = float(np.clip(rob.pos[0], -hw + rob.radius, hw - rob.radius))
                rob.pos[1] = float(np.clip(rob.pos[1], -hh + rob.radius, hh - rob.radius))
                for box in all_boxes:
                    new_pos, hit = box.resolve_circle(rob.pos, rob.radius)
                    if hit:
                        rob.pos = new_pos
                rob.pos[0] = float(np.clip(rob.pos[0], -hw + rob.radius, hw - rob.radius))
                rob.pos[1] = float(np.clip(rob.pos[1], -hh + rob.radius, hh - rob.radius))

        # 5. Communication attempt accounting (sender-controlled resource cost ONLY)
        if comm_decisions:
            for aid, c_info in comm_decisions.items():
                if aid in self.robots and c_info.get("send", False):
                    rob = self.robots[aid]
                    rob.comm_sent = True
                    recs = list(c_info.get("recipients", []))
                    msg_bytes = int(c_info.get("bytes", 48))
                    rob.comm_recipients = recs
                    rob.comm_bytes = msg_bytes
                    # Attempted count/bytes (exogenous channel drops do not alter sender resource cost)
                    n_attempts = max(len(recs), 1)
                    self.total_attempted_messages += n_attempts
                    self.total_attempted_bytes += msg_bytes * n_attempts

        # 6. Step tasks / order fulfillment
        agent_pos_map = {aid: self.robots[aid].pos for aid in self.active_agent_ids}
        task_events = self.task_manager.step(self.current_step, self.layout, agent_pos_map, self.rng)

        # 7. Compute separated rewards
        rc = self.reward_config
        rewards: Dict[str, float] = {}
        per_agent_terms: Dict[str, Dict[str, float]] = {}
        cached_waypoints: Dict[str, List[np.ndarray]] = {}

        for aid in self.active_agent_ids:
            rob = self.robots[aid]
            order = self.task_manager.agent_orders[aid]
            ev = task_events[aid]

            # Geodesic waypoint path progress toward current order target (cache waypoints for obs builder)
            wps = self.layout.nav_graph.shortest_waypoints(
                rob.pos, order.current_target_pos, blocked_boxes=closure_blocks, margin=self.config.agent_radius * 0.5
            )
            cached_waypoints[aid] = wps
            if not wps:
                curr_dist = float(np.linalg.norm(order.current_target_pos - rob.pos))
            else:
                curr_dist = float(np.linalg.norm(wps[0] - rob.pos))
                for wi in range(len(wps) - 1):
                    curr_dist += float(np.linalg.norm(wps[wi + 1] - wps[wi]))
            if ev["picked_up"] or ev["delivered"]:
                progress = 0.0
            else:
                progress = rob.prev_goal_dist - curr_dist
            rob.prev_goal_dist = curr_dist

            task_r = rc.progress_weight * progress
            if ev["picked_up"]:
                task_r += rc.pickup_reward
            if ev["delivered"]:
                task_r += rc.delivery_reward * order.priority
                if ev["on_time"]:
                    task_r += rc.on_time_bonus

            n_colls = len(rob.agent_collisions) + len(rob.obstacle_collisions) + len(rob.rack_collisions)
            safety_p = (rc.collision_penalty * n_colls) + (rc.near_miss_penalty * rob.near_misses)

            eff_p = rc.step_cost + (rc.idle_penalty if rob.idle_steps >= 10 else 0.0)

            comm_p = 0.0
            if rob.comm_sent:
                n_rec = max(len(rob.comm_recipients), 1)
                comm_p = rc.comm_msg_cost * n_rec + rc.comm_byte_cost * (rob.comm_bytes * n_rec)

            total_r = task_r - safety_p - eff_p - comm_p
            rob.step_reward = float(total_r)
            rewards[aid] = float(total_r)

            terms_dict = {
                "task_reward": float(task_r),
                "safety_penalty": float(safety_p),
                "efficiency_penalty": float(eff_p),
                "comm_cost": float(comm_p),
                "raw_return": float(total_r),
            }
            per_agent_terms[aid] = terms_dict

            self.reward_breakdown["task_reward"] += float(task_r)
            self.reward_breakdown["safety_penalty"] += float(safety_p)
            self.reward_breakdown["efficiency_penalty"] += float(eff_p)
            self.reward_breakdown["comm_cost"] += float(comm_p)

        observations, infos = self._collect_observations_and_infos(per_agent_terms, cached_waypoints=cached_waypoints)

        truncated = self.current_step >= self.config.max_steps
        terminations = {aid: False for aid in self.active_agent_ids}
        truncations = {aid: truncated for aid in self.active_agent_ids}

        return observations, rewards, terminations, truncations, infos

    def _geodesic_dist(self, start_pos: np.ndarray, goal_pos: np.ndarray, closure_blocks: List[RackBlock]) -> float:
        assert self.layout is not None
        wps = self.layout.nav_graph.shortest_waypoints(
            start_pos, goal_pos, blocked_boxes=closure_blocks, margin=self.config.agent_radius * 0.5
        )
        if not wps:
            return float(np.linalg.norm(goal_pos - start_pos))
        total = float(np.linalg.norm(wps[0] - start_pos))
        for i in range(len(wps) - 1):
            total += float(np.linalg.norm(wps[i + 1] - wps[i]))
        return total

    def _all_circle_hazards(self) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
        items: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
        for s_id, s_pos, s_rad in self.static_obstacles:
            items.append((s_id, s_pos, np.zeros(2, dtype=np.float32), s_rad))
        for fl in self.traffic_manager.forklifts:
            items.append((fl.id, fl.pos, fl.vel, fl.radius))
        return items

    def _collect_observations_and_infos(
        self,
        per_agent_reward_terms: Dict[str, Dict[str, float]],
        cached_waypoints: Optional[Dict[str, List[np.ndarray]]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        assert self.layout is not None
        closure_blocks = self.traffic_manager.active_closure_blocks()
        circle_hazards_full = self._all_circle_hazards()
        circle_hazards_lidar = [(pos, rad) for _, pos, _, rad in circle_hazards_full]
        hazards_obs = [(pos, vel, rad) for _, pos, vel, rad in circle_hazards_full]

        observations: Dict[str, np.ndarray] = {}
        infos: Dict[str, Any] = {}

        for aid in self.active_agent_ids:
            rob = self.robots[aid]
            order = self.task_manager.agent_orders[aid]
            goal_pos = order.current_target_pos
            if cached_waypoints and aid in cached_waypoints:
                waypoints = cached_waypoints[aid]
            else:
                waypoints = self.layout.nav_graph.shortest_waypoints(
                    rob.pos,
                    goal_pos,
                    blocked_boxes=closure_blocks,
                    margin=rob.radius * 0.5,
                )
            # Recompute visual rack-free path only on reset, every 5 steps, or when target changes
            if not rob.planned_waypoints or self.current_step % 5 == 0:
                vis_waypoints = self.layout.nav_graph.shortest_waypoints(
                    rob.pos,
                    goal_pos,
                    blocked_boxes=list(self.layout.racks) + closure_blocks,
                    margin=rob.radius * 0.25,
                )
                rob.planned_waypoints = [np.asarray(wp, dtype=np.float32).copy() for wp in vis_waypoints]
            if len(waypoints) > 1:
                d0 = float(np.linalg.norm(waypoints[0] - rob.pos))
                seg = waypoints[1] - waypoints[0]
                past_first = float(np.dot(seg, rob.pos - waypoints[0])) > 0.0
                next_wp = waypoints[1] if (d0 < 0.18 or past_first) else waypoints[0]
            else:
                next_wp = waypoints[0]

            peers = [
                (other.pos, other.vel, other.radius)
                for oid, other in self.robots.items()
                if oid != aid
            ]
            peer_lidar = [(p_pos, p_rad) for p_pos, _, p_rad in peers]

            lidar = compute_lidar(
                origin=rob.pos,
                heading=rob.heading,
                num_rays=self.config.lidar_num_rays,
                max_range=self.config.lidar_range,
                half_w=self.layout.half_w,
                half_h=self.layout.half_h,
                racks=self.layout.racks,
                circle_obstacles=circle_hazards_lidar,
                peer_positions=peer_lidar,
                closure_blocks=closure_blocks,
            )
            rob.lidar = lidar

            obs = build_local_observation(
                agent_pos=rob.pos,
                agent_vel=rob.vel,
                agent_heading=rob.heading,
                agent_battery=rob.battery,
                cargo_loaded=order.cargo_loaded,
                goal_pos=goal_pos,
                next_waypoint=next_wp,
                is_loading=order.phase in ("LOADING", "UNLOADING"),
                task_priority=order.priority,
                max_speed=rob.max_speed,
                layout=self.layout,
                sensor_range=self.config.sensor_range,
                lidar_readings=lidar,
                visible_peers=peers,
                hazards=hazards_obs,
                closure_blocks=closure_blocks,
                agent_radius=rob.radius,
                max_obs_neighbors=self.config.max_obs_neighbors,
            )

            delta_obs = float(np.linalg.norm(obs - rob.last_obs)) if rob.last_obs is not None else 0.0
            rob.last_obs = obs.copy()
            observations[aid] = obs

            infos[aid] = {
                "pos": rob.pos.copy(),
                "vel": rob.vel.copy(),
                "heading": rob.heading,
                "delta_obs": delta_obs,
                "next_waypoint": next_wp.copy(),
                "goal_pos": goal_pos.copy(),
                "order_id": order.order_id,
                "order_phase": order.phase,
                "cargo_loaded": order.cargo_loaded,
                "agent_collisions": list(rob.agent_collisions),
                "obstacle_collisions": list(rob.obstacle_collisions),
                "rack_collisions": list(rob.rack_collisions),
                "near_misses": rob.near_misses,
                "comm_sent": rob.comm_sent,
                "comm_recipients": list(rob.comm_recipients),
                "comm_bytes": rob.comm_bytes,
                "reward_terms": per_agent_reward_terms.get(aid, {}),
                "completed_orders": len(self.task_manager.completed_orders),
                "layout_seed": self.layout.seed,
                "current_step": self.current_step,
            }

        return observations, infos

    def get_global_state(self) -> np.ndarray:
        """
        Centralized global state vector for CTDE critic ONLY.
        Fixed dimension across variable active fleet sizes via `max_agents` padding + active flag.
        """
        assert self.layout is not None
        hw = max(self.layout.half_w, 1e-4)
        hh = max(self.layout.half_h, 1e-4)
        spd = max(self.config.max_agent_speed, 1e-6)

        agent_block = np.zeros((self.config.max_agents, 8), dtype=np.float32)
        for aid in self.active_agent_ids:
            rob = self.robots[aid]
            order = self.task_manager.agent_orders[aid]
            s = rob.slot_idx
            agent_block[s, 0] = 1.0
            agent_block[s, 1] = float(rob.pos[0]) / hw
            agent_block[s, 2] = float(rob.pos[1]) / hh
            agent_block[s, 3] = float(rob.vel[0]) / spd
            agent_block[s, 4] = float(rob.vel[1]) / spd
            agent_block[s, 5] = 1.0 if order.cargo_loaded else 0.0
            agent_block[s, 6] = float(np.clip((order.current_target_pos[0] - rob.pos[0]) / self.layout.width, -1.0, 1.0))
            agent_block[s, 7] = float(np.clip((order.current_target_pos[1] - rob.pos[1]) / self.layout.height, -1.0, 1.0))

        hazards = self._all_circle_hazards()
        hazard_block = np.zeros((4, 5), dtype=np.float32)
        for idx, (_, h_pos, h_vel, _) in enumerate(hazards[:4]):
            hazard_block[idx, 0] = 1.0
            hazard_block[idx, 1] = float(h_pos[0]) / hw
            hazard_block[idx, 2] = float(h_pos[1]) / hh
            hazard_block[idx, 3] = float(h_vel[0]) / spd
            hazard_block[idx, 4] = float(h_vel[1]) / spd

        summary = np.array(
            [
                float(len(self.active_agent_ids)) / max(self.config.max_agents, 1),
                float(len(self.task_manager.pending_orders)) / 12.0,
                float(len(self.task_manager.completed_orders)) / 20.0,
                1.0 if self.traffic_manager.active_closure_blocks() else 0.0,
                float(self.layout.width / max(self.layout.height, 1e-4)) - 1.0,
                float(self.deadlock_steps) / max(self.current_step * max(len(self.active_agent_ids), 1), 1),
            ],
            dtype=np.float32,
        )

        return np.concatenate([agent_block.reshape(-1), hazard_block.reshape(-1), summary]).astype(np.float32)

    def get_episode_metrics(self) -> Dict[str, Any]:
        n_active = max(len(self.active_agent_ids), 1)
        steps = max(self.current_step, 1)
        return {
            "steps": self.current_step,
            "num_agents": len(self.active_agent_ids),
            "layout_seed": self.layout.seed if self.layout else -1,
            "layout_preset": self.layout.preset if self.layout else "",
            "completed_orders": len(self.task_manager.completed_orders),
            "throughput_per_1k_steps": float(len(self.task_manager.completed_orders) / steps * 1000.0),
            "mean_order_completion_steps": self.task_manager.mean_completion_steps,
            "total_collisions": self.total_collisions,
            "collisions_per_1k_robot_steps": float(self.total_collisions / (steps * n_active) * 1000.0),
            "total_near_misses": self.total_near_misses,
            "deadlock_steps": self.deadlock_steps,
            "min_inter_robot_dist": float(self.min_inter_robot_dist) if self.min_inter_robot_dist < 1e6 else 1.0,
            "attempted_messages": self.total_attempted_messages,
            "attempted_bytes": self.total_attempted_bytes,
            "reward_breakdown": dict(self.reward_breakdown),
        }

    def get_render_snapshot(self) -> Dict[str, Any]:
        """Pure data snapshot of current warehouse layout, agents, hazards, and tasks (no UI coupling)."""
        assert self.layout is not None
        hw, hh = self.layout.half_w, self.layout.half_h

        span = 0.82
        max_dim = max(self.layout.width, self.layout.height, 1e-6)
        scale = span / max_dim
        floor_pad = 0.025

        def to_norm(p: np.ndarray) -> Dict[str, float]:
            return {
                "x": float(0.5 + float(p[0]) * scale),
                "y": float(0.5 + float(p[1]) * scale),
            }

        floor_bounds = {
            "min_x": float(0.5 - hw * scale - floor_pad),
            "max_x": float(0.5 + hw * scale + floor_pad),
            "min_y": float(0.5 - hh * scale - floor_pad),
            "max_y": float(0.5 + hh * scale + floor_pad),
        }

        agents_data = []
        for aid in self.active_agent_ids:
            rob = self.robots[aid]
            order = self.task_manager.agent_orders[aid]
            agents_data.append(
                {
                    "id": rob.id,
                    "slot_idx": rob.slot_idx,
                    "position": to_norm(rob.pos),
                    "raw_pos": [float(rob.pos[0]), float(rob.pos[1])],
                    "velocity": [float(rob.vel[0]), float(rob.vel[1])],
                    "heading": float(rob.heading),
                    "speed": float(np.linalg.norm(rob.vel)),
                    "lidar": rob.lidar.tolist(),
                    "lidar_range_norm": float(self.config.lidar_range * scale),
                    "planned_path": [to_norm(wp) for wp in rob.planned_waypoints],
                    "battery": float(rob.battery),
                    "cargo_loaded": order.cargo_loaded,
                    "radius": float(rob.radius * scale),
                    "mission": {
                        "order_id": order.order_id,
                        "pickup_station_id": order.pickup_station_id,
                        "delivery_station_id": order.delivery_station_id,
                        "phase": order.phase,
                        "priority": order.priority,
                        "cargo_loaded": order.cargo_loaded,
                        "task_name": f"ORD #{order.order_id}: {order.phase}",
                    },
                    "collisions": {
                        "agents": list(rob.agent_collisions),
                        "obstacles": list(rob.obstacle_collisions) + list(rob.rack_collisions),
                    },
                    "reward": float(rob.step_reward),
                    "communication": {
                        "sent": rob.comm_sent,
                        "bytes": rob.comm_bytes,
                        "recipients": list(rob.comm_recipients),
                    },
                }
            )

        obstacles_data = []
        for s_id, s_pos, s_rad in self.static_obstacles:
            obstacles_data.append(
                {
                    "id": s_id,
                    "position": to_norm(s_pos),
                    "radius": float(s_rad * scale),
                    "is_dynamic": False,
                    "type": "pallet_stack",
                    "name": s_id.upper(),
                }
            )
        for fl in self.traffic_manager.forklifts:
            obstacles_data.append(
                {
                    "id": fl.id,
                    "position": to_norm(fl.pos),
                    "radius": float(fl.radius * scale),
                    "is_dynamic": True,
                    "type": "forklift",
                    "name": f"FL-{int(fl.id.split('_')[-1]) + 1:02d}" if "_" in fl.id else fl.id.upper(),
                    "velocity": [float(fl.vel[0]), float(fl.vel[1])],
                    "heading": float(fl.heading),
                }
            )
        for cl in self.traffic_manager.closures:
            if cl.active:
                obstacles_data.append(
                    {
                        "id": cl.id,
                        "position": to_norm(np.array([cl.block.cx, cl.block.cy], dtype=np.float32)),
                        "radius": float(max(cl.block.half_w, cl.block.half_h) * scale),
                        "is_dynamic": False,
                        "type": "hazard_cone",
                        "name": f"CLOSURE ({cl.aisle_id})",
                    }
                )

        stations_data = [
            {
                "id": st.id,
                "station_type": st.station_type,
                "label": st.label,
                "position": to_norm(st.pos),
                "radius": float(st.radius * scale),
            }
            for st in self.layout.stations
        ]

        racks_data = [
            {
                "id": r.id,
                "cx_norm": float(0.5 + float(r.cx) * scale),
                "cy_norm": float(0.5 + float(r.cy) * scale),
                "w_norm": float(2.0 * r.half_w * scale),
                "h_norm": float(2.0 * r.half_h * scale),
                "orientation": r.orientation,
            }
            for r in self.layout.racks
        ]

        aisles_data = [
            {
                "id": a.id,
                "p1": to_norm(a.p1),
                "p2": to_norm(a.p2),
                "orientation": a.orientation,
            }
            for a in self.layout.aisles
        ]

        return {
            "step": self.current_step,
            "max_steps": self.config.max_steps,
            "layout_seed": self.layout.seed,
            "layout_preset": self.layout.preset,
            "warehouse_width": self.layout.width,
            "warehouse_height": self.layout.height,
            "lidar_range_norm": float(self.config.lidar_range * scale),
            "floor_bounds": floor_bounds,
            "racks": racks_data,
            "aisles": aisles_data,
            "stations": stations_data,
            "agents": agents_data,
            "obstacles": obstacles_data,
            "stats": {
                "total_collisions": self.total_collisions,
                "total_near_misses": self.total_near_misses,
                "total_messages": self.total_attempted_messages,
                "total_bytes": self.total_attempted_bytes,
                "completed_orders": len(self.task_manager.completed_orders),
                "pending_orders": len(self.task_manager.pending_orders),
            },
        }
