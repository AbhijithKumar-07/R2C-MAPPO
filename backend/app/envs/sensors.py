"""
Warehouse Sensors & Strictly Decentralized Observation Builder.
Implements geometric LiDAR raycasting (walls, racks, closures, obstacles, forklifts, peers)
and fixed-dimension local observations supporting variable fleet sizes without global leakage.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from backend.app.envs.geometry import RackBlock, WarehouseLayout


def ray_circle_intersect(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    radius: float,
    max_range: float,
) -> float:
    """Exact ray-circle intersection distance in [0, max_range]."""
    ocx = float(origin[0]) - float(center[0])
    ocy = float(origin[1]) - float(center[1])
    c_coef = ocx * ocx + ocy * ocy - radius * radius
    if c_coef <= 0.0:
        return 0.0
    b_coef = ocx * float(direction[0]) + ocy * float(direction[1])
    disc = b_coef * b_coef - c_coef
    if disc < 0.0:
        return max_range
    t = -b_coef - math.sqrt(disc)
    if 0.0 <= t < max_range:
        return t
    return max_range


def compute_lidar(
    origin: np.ndarray,
    heading: float,
    num_rays: int,
    max_range: float,
    half_w: float,
    half_h: float,
    racks: List[RackBlock],
    circle_obstacles: List[Tuple[np.ndarray, float]],
    peer_positions: List[Tuple[np.ndarray, float]],
    closure_blocks: Optional[List[RackBlock]] = None,
) -> np.ndarray:
    """
    Casts `num_rays` evenly spaced 360-deg rays in the robot's local heading frame
    against warehouse perimeter walls, racks, temporary closures, circular obstacles/forklifts,
    and peer robots. Returns normalized distances in [0.0, 1.0].
    """
    n_rays = max(int(num_rays), 1)
    rng_max = float(max_range)
    angles = heading + np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    readings = np.ones(n_rays, dtype=np.float32)

    all_boxes = list(racks)
    if closure_blocks:
        all_boxes.extend(closure_blocks)

    ox, oy = float(origin[0]), float(origin[1])

    for idx, angle in enumerate(angles):
        dx = float(np.cos(angle))
        dy = float(np.sin(angle))
        direction = np.array([dx, dy], dtype=np.float32)
        min_dist = rng_max

        # 1. Perimeter walls
        if dx > 1e-8:
            t = (half_w - ox) / dx
            if 0.0 <= t < min_dist:
                min_dist = t
        elif dx < -1e-8:
            t = (-half_w - ox) / dx
            if 0.0 <= t < min_dist:
                min_dist = t

        if dy > 1e-8:
            t = (half_h - oy) / dy
            if 0.0 <= t < min_dist:
                min_dist = t
        elif dy < -1e-8:
            t = (-half_h - oy) / dy
            if 0.0 <= t < min_dist:
                min_dist = t

        # 2. Racks & temporary closures
        for box in all_boxes:
            t_box = box.ray_intersect(origin, direction, min_dist)
            if t_box < min_dist:
                min_dist = t_box

        # 3. Circular obstacles & forklifts
        for c_pos, c_rad in circle_obstacles:
            t_circ = ray_circle_intersect(origin, direction, c_pos, c_rad, min_dist)
            if t_circ < min_dist:
                min_dist = t_circ

        # 4. Peer robots
        for p_pos, p_rad in peer_positions:
            t_peer = ray_circle_intersect(origin, direction, p_pos, p_rad, min_dist)
            if t_peer < min_dist:
                min_dist = t_peer

        readings[idx] = min(1.0, max(0.0, min_dist / rng_max))

    return readings


def compute_pairwise_ttc(
    rel_pos: np.ndarray,
    rel_vel: np.ndarray,
    combined_radius: float,
    horizon: float = 20.0,
) -> Tuple[float, float, float]:
    """
    Computes closing speed, Time-to-Collision (clamped to horizon), and minimum predicted
    separation over [0, horizon].
    """
    rpx, rpy = float(rel_pos[0]), float(rel_pos[1])
    rvx, rvy = float(rel_vel[0]), float(rel_vel[1])
    dist = math.hypot(rpx, rpy) + 1e-8
    dot_pv = rpx * rvx + rpy * rvy
    closing_speed = -dot_pv / dist
    rel_speed_sq = rvx * rvx + rvy * rvy

    if rel_speed_sq > 1e-8 and closing_speed > 0.0:
        t_raw = -dot_pv / rel_speed_sq
        t_star = 0.0 if t_raw < 0.0 else (horizon if t_raw > horizon else t_raw)
    else:
        t_star = 0.0

    d_min = math.hypot(rpx + t_star * rvx, rpy + t_star * rvy)
    if d_min <= combined_radius and closing_speed > 0.0:
        ttc = t_star
    elif closing_speed > 0.0:
        ttc = min(horizon, max(0.0, (dist - combined_radius) / closing_speed))
    else:
        ttc = horizon

    return closing_speed, float(ttc), d_min


def local_obs_dim(lidar_num_rays: int = 8, max_obs_neighbors: int = 3) -> int:
    # own(8) + task/nav(7) + neighbors(5 * K) + hazard(5) + lidar(R) + risk_summary(4)
    return 8 + 7 + (5 * max_obs_neighbors) + 5 + lidar_num_rays + 4


def global_state_dim(max_agents: int = 8, max_hazards: int = 4) -> int:
    # per_agent(8 * max_agents) + hazards(5 * max_hazards) + global_summary(6)
    return (8 * max_agents) + (5 * max_hazards) + 6


def build_local_observation(
    agent_pos: np.ndarray,
    agent_vel: np.ndarray,
    agent_heading: float,
    agent_battery: float,
    cargo_loaded: bool,
    goal_pos: np.ndarray,
    next_waypoint: np.ndarray,
    is_loading: bool,
    task_priority: float,
    max_speed: float,
    layout: WarehouseLayout,
    sensor_range: float,
    lidar_readings: np.ndarray,
    visible_peers: List[Tuple[np.ndarray, np.ndarray, float]],
    hazards: List[Tuple[np.ndarray, np.ndarray, float]],
    closure_blocks: List[RackBlock],
    agent_radius: float,
    max_obs_neighbors: int = 3,
) -> np.ndarray:
    """
    Constructs a strictly decentralized, fixed-dimension local observation vector.
    Only neighbors and hazards within `sensor_range` are exposed.
    """
    scale_x = max(layout.half_w, 1e-4)
    scale_y = max(layout.half_h, 1e-4)
    scale_pos = np.array([scale_x, scale_y], dtype=np.float32)
    scale_rel = np.array([layout.width, layout.height], dtype=np.float32)
    spd = max(max_speed, 1e-6)

    # 1. Own state (8)
    own = np.array(
        [
            float(agent_vel[0]) / spd,
            float(agent_vel[1]) / spd,
            float(agent_pos[0]) / scale_x,
            float(agent_pos[1]) / scale_y,
            float(np.cos(agent_heading)),
            float(np.sin(agent_heading)),
            float(np.clip(agent_battery / 100.0, 0.0, 1.0)),
            1.0 if cargo_loaded else 0.0,
        ],
        dtype=np.float32,
    )

    # 2. Local task & navigation waypoint (7)
    rel_goal = np.clip((goal_pos - agent_pos) / scale_rel, -1.0, 1.0)
    goal_dist = float(np.linalg.norm(goal_pos - agent_pos)) / max(np.hypot(layout.width, layout.height), 1e-4)
    rel_wp = np.clip((next_waypoint - agent_pos) / scale_rel, -1.0, 1.0)
    task_vec = np.array(
        [
            float(rel_goal[0]),
            float(rel_goal[1]),
            float(np.clip(goal_dist, 0.0, 1.0)),
            1.0 if is_loading else 0.0,
            float(np.clip(task_priority / 2.0, 0.0, 1.0)),
            float(rel_wp[0]),
            float(rel_wp[1]),
        ],
        dtype=np.float32,
    )

    # 3. Nearest `max_obs_neighbors` locally sensed peer robots within sensor_range (5 * K)
    in_range_peers = [
        (p_pos, p_vel, p_rad, float(np.linalg.norm(p_pos - agent_pos)))
        for p_pos, p_vel, p_rad in visible_peers
        if float(np.linalg.norm(p_pos - agent_pos)) <= sensor_range
    ]
    in_range_peers.sort(key=lambda item: item[3])

    nbr_feats = np.zeros(5 * max_obs_neighbors, dtype=np.float32)
    min_mate_dist = sensor_range
    min_ttc = 20.0
    for k in range(min(max_obs_neighbors, len(in_range_peers))):
        p_pos, p_vel, p_rad, dist = in_range_peers[k]
        rel_p = p_pos - agent_pos
        rel_v = p_vel - agent_vel
        _, ttc, _ = compute_pairwise_ttc(rel_p, rel_v, agent_radius + p_rad, horizon=20.0)
        min_mate_dist = min(min_mate_dist, dist)
        min_ttc = min(min_ttc, ttc)
        base = k * 5
        nbr_feats[base] = 1.0
        nbr_feats[base + 1 : base + 3] = np.clip(rel_p / sensor_range, -1.0, 1.0)
        nbr_feats[base + 3 : base + 5] = np.clip(rel_v / (2.0 * spd), -1.0, 1.0)

    # 4. Nearest locally sensed dynamic hazard/obstacle within sensor_range (5)
    in_range_hazards = [
        (h_pos, h_vel, h_rad, float(np.linalg.norm(h_pos - agent_pos)))
        for h_pos, h_vel, h_rad in hazards
        if float(np.linalg.norm(h_pos - agent_pos)) <= sensor_range
    ]
    haz_feats = np.zeros(5, dtype=np.float32)
    if in_range_hazards:
        h_pos, h_vel, h_rad, h_dist = min(in_range_hazards, key=lambda item: item[3])
        rel_hp = h_pos - agent_pos
        rel_hv = h_vel - agent_vel
        _, ttc_h, _ = compute_pairwise_ttc(rel_hp, rel_hv, agent_radius + h_rad, horizon=20.0)
        min_ttc = min(min_ttc, ttc_h)
        haz_feats[0] = 1.0
        haz_feats[1:3] = np.clip(rel_hp / sensor_range, -1.0, 1.0)
        haz_feats[3:5] = np.clip(h_vel / spd, -1.0, 1.0)

    # 5. LiDAR readings (num_rays)
    lidar = np.asarray(lidar_readings, dtype=np.float32)

    # 6. Local risk & closure indicators (4)
    min_lidar = float(np.min(lidar)) if len(lidar) > 0 else 1.0
    closure_near = 1.0 if any(
        cb.contains(float(agent_pos[0]), float(agent_pos[1]), margin=sensor_range * 0.5)
        for cb in closure_blocks
    ) else 0.0
    risk_summary = np.array(
        [
            float(np.clip(min_mate_dist / sensor_range, 0.0, 1.0)),
            float(np.clip(min_ttc / 20.0, 0.0, 1.0)),
            min_lidar,
            closure_near,
        ],
        dtype=np.float32,
    )

    return np.concatenate([own, task_vec, nbr_feats, haz_feats, lidar, risk_summary]).astype(np.float32)
