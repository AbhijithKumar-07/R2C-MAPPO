"""
Dynamic Warehouse Traffic, Forklifts, Temporary Aisle Closures & Congestion.
Replaces hard-coded patrol paths with layout-derived aisle patrols and seeded operational events.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.app.envs.geometry import AisleSegment, RackBlock, WarehouseLayout


def _dist_point_to_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


@dataclass
class ForkliftState:
    """Moving counterbalance/reach-truck hazard patrolling a generated aisle."""
    id: str
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    base_speed: float
    waypoints: List[np.ndarray]
    wp_idx: int = 1
    forward: bool = True
    pause_timer: int = 0
    heading: float = 0.0


@dataclass
class AisleClosure:
    """Temporary operational blockage along a corridor segment."""
    id: str
    aisle_id: str
    block: RackBlock
    start_step: int
    end_step: int
    active: bool = False


class TrafficManager:
    """Manages moving forklifts, temporary aisle closures, and congestion metrics."""

    def __init__(
        self,
        num_forklifts: int = 2,
        forklift_speed: float = 0.022,
        forklift_radius: float = 0.048,
        enable_closures: bool = True,
    ):
        self.num_forklifts = num_forklifts
        self.forklift_speed = forklift_speed
        self.forklift_radius = forklift_radius
        self.enable_closures = enable_closures

        self.forklifts: List[ForkliftState] = []
        self.closures: List[AisleClosure] = []
        self._layout: Optional[WarehouseLayout] = None
        self._static_obstacles: List[Tuple[str, np.ndarray, float]] = []

    @staticmethod
    def _clamp_point(pos: np.ndarray, layout: WarehouseLayout, radius: float) -> np.ndarray:
        out = pos.copy()
        out[0] = float(np.clip(out[0], -layout.half_w + radius, layout.half_w - radius))
        out[1] = float(np.clip(out[1], -layout.half_h + radius, layout.half_h - radius))
        return out

    def _is_clear(
        self,
        pos: np.ndarray,
        radius: float,
        layout: WarehouseLayout,
        static_obstacles: List[Tuple[str, np.ndarray, float]],
        closures: List[RackBlock],
        other_positions: List[Tuple[np.ndarray, float]],
        margin: float = 0.01,
    ) -> bool:
        if abs(float(pos[0])) > layout.half_w - radius - 0.005 or abs(float(pos[1])) > layout.half_h - radius - 0.005:
            return False
        for box in list(layout.racks) + closures:
            if box.contains(float(pos[0]), float(pos[1]), margin=radius + margin):
                return False
        for _, s_pos, s_rad in static_obstacles:
            if float(np.linalg.norm(pos - s_pos)) < radius + s_rad + margin:
                return False
        for o_pos, o_rad in other_positions:
            if float(np.linalg.norm(pos - o_pos)) < radius + o_rad + margin:
                return False
        return True

    def _trim_patrol_segment(
        self,
        aisle: AisleSegment,
        layout: WarehouseLayout,
        radius: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p1 = self._clamp_point(aisle.p1, layout, radius + 0.02)
        p2 = self._clamp_point(aisle.p2, layout, radius + 0.02)
        return p1, p2

    def _resolve_all_forklifts(
        self,
        layout: Optional[WarehouseLayout],
        static_obstacles: List[Tuple[str, np.ndarray, float]],
        closures: List[RackBlock],
    ) -> None:
        if layout is None or not self.forklifts:
            return

        for _ in range(3):
            for idx, fl in enumerate(self.forklifts):
                # 1. Perimeter boundary clamp
                fl.pos = self._clamp_point(fl.pos, layout, fl.radius)

                # 2. Rack and active closure AABB separation
                for box in list(layout.racks) + closures:
                    new_pos, hit = box.resolve_circle(fl.pos, fl.radius)
                    if hit:
                        push = new_pos - fl.pos
                        fl.pos = new_pos
                        if float(np.dot(push, fl.vel)) < 0.0:
                            fl.vel = np.zeros(2, dtype=np.float32)

                # 3. Static floor obstacle (pallet stack) separation
                for _, s_pos, s_rad in static_obstacles:
                    diff = fl.pos - s_pos
                    dist = float(np.linalg.norm(diff))
                    min_sep = fl.radius + s_rad + 0.004
                    if dist < min_sep:
                        if dist > 1e-6:
                            normal = diff / dist
                        else:
                            # deterministic side eject orthogonal to aisle axis
                            unit = fl.waypoints[1] - fl.waypoints[0]
                            norm_u = float(np.linalg.norm(unit)) + 1e-8
                            normal = np.array([-unit[1] / norm_u, unit[0] / norm_u], dtype=np.float32)
                        fl.pos = (s_pos + normal * min_sep).astype(np.float32)

                # 4. Pairwise forklift-vs-forklift non-penetration
                for jdx in range(idx + 1, len(self.forklifts)):
                    other = self.forklifts[jdx]
                    diff = fl.pos - other.pos
                    dist = float(np.linalg.norm(diff))
                    min_sep = fl.radius + other.radius + 0.004
                    if dist < min_sep:
                        normal = diff / (dist + 1e-8) if dist > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)
                        push = normal * (min_sep - dist) * 0.5
                        fl.pos = (fl.pos + push).astype(np.float32)
                        other.pos = (other.pos - push).astype(np.float32)

            # Final wall clamp after separations
            for fl in self.forklifts:
                fl.pos = self._clamp_point(fl.pos, layout, fl.radius)

    def reset(
        self,
        layout: WarehouseLayout,
        rng: np.random.Generator,
        max_steps: int = 200,
        static_obstacles: Optional[List[Tuple[str, np.ndarray, float]]] = None,
    ) -> None:
        self.forklifts = []
        self.closures = []
        self._layout = layout
        self._static_obstacles = list(static_obstacles or [])

        if not layout.aisles:
            return

        # Prefer longer aisles whose centerline stays clear of static obstacles
        def _aisle_score(aisle: AisleSegment) -> Tuple[int, float]:
            blocked_count = sum(
                1
                for _, s_pos, s_rad in self._static_obstacles
                if _dist_point_to_segment(s_pos, aisle.p1, aisle.p2) < (self.forklift_radius + s_rad + 0.02)
            )
            length = float(np.linalg.norm(aisle.p2 - aisle.p1))
            return (0 if blocked_count == 0 else 1, -length)

        ordered_aisles = sorted(layout.aisles, key=_aisle_score)
        clean_aisles = [a for a in ordered_aisles if _aisle_score(a)[0] == 0]
        pool = clean_aisles if len(clean_aisles) >= self.num_forklifts else ordered_aisles

        chosen_indices = (
            rng.choice(len(pool), size=min(self.num_forklifts, len(pool)), replace=False)
            if self.num_forklifts > 0 and pool
            else []
        )

        patrol_aisle_ids: set = set()
        for idx, a_idx in enumerate(chosen_indices):
            aisle: AisleSegment = pool[int(a_idx)]
            patrol_aisle_ids.add(aisle.id)
            p1, p2 = self._trim_patrol_segment(aisle, layout, self.forklift_radius)

            # Pick a collision-free initial position along [p1, p2]
            existing = [(f.pos, f.radius) for f in self.forklifts]
            t_candidates = list(rng.uniform(0.18, 0.82, size=16))
            init_pos = 0.5 * (p1 + p2)
            for t0 in t_candidates:
                cand = ((1.0 - float(t0)) * p1 + float(t0) * p2).astype(np.float32)
                if self._is_clear(cand, self.forklift_radius, layout, self._static_obstacles, [], existing, margin=0.02):
                    init_pos = cand
                    break

            dir_vec = p2 - p1
            norm = float(np.linalg.norm(dir_vec)) + 1e-8
            unit_dir = dir_vec / norm
            speed = self.forklift_speed * float(rng.uniform(0.85, 1.15))
            self.forklifts.append(
                ForkliftState(
                    id=f"forklift_{idx}",
                    pos=init_pos.astype(np.float32),
                    vel=(unit_dir * speed).astype(np.float32),
                    radius=self.forklift_radius,
                    base_speed=speed,
                    waypoints=[p1.copy(), p2.copy()],
                    wp_idx=1,
                    forward=True,
                    pause_timer=0,
                    heading=float(np.arctan2(unit_dir[1], unit_dir[0])),
                )
            )

        self._resolve_all_forklifts(layout, self._static_obstacles, [])

        # Schedule temporary aisle closure preferably on a non-forklift aisle clear of obstacles & stations
        if self.enable_closures and len(layout.aisles) > 2:
            non_fl_aisles = [a for a in layout.aisles if a.id not in patrol_aisle_ids]
            c_pool = non_fl_aisles if non_fl_aisles else layout.aisles
            closure_aisle = c_pool[int(rng.integers(0, len(c_pool)))]
            mid = 0.5 * (closure_aisle.p1 + closure_aisle.p2)
            bar_hw = 0.045 if closure_aisle.orientation == "horizontal" else min(closure_aisle.width * 0.25, 0.05)
            bar_hh = min(closure_aisle.width * 0.25, 0.05) if closure_aisle.orientation == "horizontal" else 0.045
            start_step = int(rng.integers(max(10, max_steps // 6), max(20, max_steps // 2)))
            duration = int(rng.integers(25, max(35, max_steps // 3)))
            self.closures.append(
                AisleClosure(
                    id="closure_0",
                    aisle_id=closure_aisle.id,
                    block=RackBlock(
                        id="temp_closure_0",
                        cx=float(mid[0]),
                        cy=float(mid[1]),
                        half_w=float(bar_hw),
                        half_h=float(bar_hh),
                        orientation=closure_aisle.orientation,
                    ),
                    start_step=start_step,
                    end_step=start_step + duration,
                    active=False,
                )
            )

    def step(
        self,
        current_step: int,
        rng: np.random.Generator,
        layout: Optional[WarehouseLayout] = None,
        static_obstacles: Optional[List[Tuple[str, np.ndarray, float]]] = None,
        robot_positions: Optional[List[Tuple[np.ndarray, float, float]]] = None,
    ) -> None:
        if layout is not None:
            self._layout = layout
        if static_obstacles is not None:
            self._static_obstacles = list(static_obstacles)

        # Update temporary aisle closures (do not activate closure directly on top of a forklift/robot)
        for cl in self.closures:
            should_be_active = cl.start_step <= current_step < cl.end_step
            if should_be_active and not cl.active:
                occupied = any(cl.block.contains(float(f.pos[0]), float(f.pos[1]), margin=f.radius + 0.02) for f in self.forklifts)
                if not occupied and robot_positions:
                    occupied = any(cl.block.contains(float(r_pos[0]), float(r_pos[1]), margin=r_rad + 0.02) for r_pos, r_rad, _ in robot_positions)
                if occupied:
                    # Defer activation by 1 step until corridor clears
                    cl.start_step += 1
                    cl.end_step += 1
                    cl.active = False
                    continue
            cl.active = should_be_active

        closures = self.active_closure_blocks()
        obs_list = self._static_obstacles
        active_layout = self._layout

        # Update forklift patrols with obstacle/closure/forklift lookahead and yielding
        for idx, fl in enumerate(self.forklifts):
            if fl.pause_timer > 0:
                fl.pause_timer -= 1
                fl.vel = np.zeros(2, dtype=np.float32)
                continue

            target = fl.waypoints[fl.wp_idx]
            diff = target - fl.pos
            dist = float(np.linalg.norm(diff))
            if dist <= fl.base_speed * 1.2:
                fl.pos = target.copy()
                fl.vel = np.zeros(2, dtype=np.float32)
                fl.pause_timer = int(rng.integers(3, 8))
                fl.wp_idx = 0 if fl.wp_idx == 1 else 1
                continue

            unit = diff / (dist + 1e-8)
            speed_jitter = float(rng.uniform(0.9, 1.1))
            step_vec = (unit * fl.base_speed * speed_jitter).astype(np.float32)
            cand_pos = fl.pos + step_vec
            lookahead = fl.pos + unit * (fl.base_speed * 2.2)

            # Check static obstacles and closures ahead -> brake & reverse patrol before colliding
            blocked_ahead = False
            for _, s_pos, s_rad in obs_list:
                safe_d = fl.radius + s_rad + 0.012
                if float(np.linalg.norm(cand_pos - s_pos)) < safe_d or float(np.linalg.norm(lookahead - s_pos)) < safe_d:
                    if float(np.dot(s_pos - fl.pos, unit)) > 0.0:
                        blocked_ahead = True
                        break

            if not blocked_ahead:
                for cl_box in closures:
                    if cl_box.contains(float(cand_pos[0]), float(cand_pos[1]), margin=fl.radius + 0.01) or cl_box.contains(
                        float(lookahead[0]), float(lookahead[1]), margin=fl.radius + 0.01
                    ):
                        blocked_ahead = True
                        break

            if not blocked_ahead and active_layout is not None:
                if abs(float(cand_pos[0])) > active_layout.half_w - fl.radius or abs(float(cand_pos[1])) > active_layout.half_h - fl.radius:
                    blocked_ahead = True

            if blocked_ahead:
                fl.vel = np.zeros(2, dtype=np.float32)
                fl.pause_timer = 3
                fl.wp_idx = 0 if fl.wp_idx == 1 else 1
                fl.heading = float(np.arctan2(-unit[1], -unit[0]))
                continue

            # Yield to another forklift ahead on intersection / head-on path
            yield_to_peer = False
            for jdx, other in enumerate(self.forklifts):
                if jdx == idx:
                    continue
                rel = other.pos - fl.pos
                d_peer = float(np.linalg.norm(rel))
                safe_peer = fl.radius + other.radius + 0.04
                if d_peer < safe_peer * 1.4 and float(np.dot(rel, unit)) > 0.0:
                    # Lower-index forklift holds right-of-way unless other is already stopped ahead
                    if idx > jdx or float(np.linalg.norm(other.vel)) < 1e-4:
                        yield_to_peer = True
                        break

            if not yield_to_peer and robot_positions:
                # Yield politely if a stationary/loading AMR is directly ahead in the forklift lane
                for r_pos, r_rad, r_speed in robot_positions:
                    rel_r = r_pos - fl.pos
                    d_r = float(np.linalg.norm(rel_r))
                    if r_speed < 0.004 and d_r < (fl.radius + r_rad + 0.045) and float(np.dot(rel_r, unit)) > 0.0:
                        yield_to_peer = True
                        break

            if yield_to_peer:
                fl.vel = np.zeros(2, dtype=np.float32)
                fl.pause_timer = 2
                continue

            fl.vel = step_vec
            fl.pos = cand_pos
            fl.heading = float(np.arctan2(fl.vel[1], fl.vel[0]))

        # Hard physical non-penetration projection across walls, racks, closures, static obstacles, and forklifts
        self._resolve_all_forklifts(active_layout, obs_list, closures)

    def active_closure_blocks(self) -> List[RackBlock]:
        return [cl.block for cl in self.closures if cl.active]
