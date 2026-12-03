"""
Classical Heuristic Planner Baseline (A* over Layout-Derived Nav Graph + Potential Field Avoidance).
Explicitly separated from learned neural policies and never labeled as R2C-MAPPO.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from backend.app.envs.warehouse_env import WarehouseEnv


class HeuristicAStarPlanner:
    """
    Layout-aware classical planner using A* waypoints from `env.layout.nav_graph`
    and local potential-field repulsion against peer robots, racks, and forklifts.
    """

    def __init__(self, comm_mode: str = "none"):
        self.name = "Heuristic-A*"
        self.comm_mode = comm_mode

    def select_actions(self, env: WarehouseEnv) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        assert env.layout is not None
        actions: Dict[str, np.ndarray] = {}
        comm_decisions: Dict[str, Any] = {}
        closures = env.traffic_manager.active_closure_blocks()

        for aid in env.active_agent_ids:
            rob = env.robots[aid]
            order = env.task_manager.agent_orders[aid]
            if order.phase in ("LOADING", "UNLOADING"):
                actions[aid] = np.zeros(2, dtype=np.float32)
                comm_decisions[aid] = {"send": False, "recipients": [], "bytes": 0}
                continue

            goal = order.current_target_pos
            all_boxes = list(env.layout.racks) + closures
            goal_dist = float(np.linalg.norm(goal - rob.pos))
            los_goal = goal_dist < 0.22 and not any(
                box.segment_intersects(rob.pos, goal, margin=rob.radius * 1.65) for box in all_boxes
            )
            if los_goal:
                wp = goal
            else:
                waypoints = env.layout.nav_graph.shortest_waypoints(
                    rob.pos, goal, blocked_boxes=all_boxes, margin=rob.radius * 1.25
                )
                if len(waypoints) > 1:
                    d0 = float(np.linalg.norm(waypoints[0] - rob.pos))
                    seg = waypoints[1] - waypoints[0]
                    past_first = float(np.dot(seg, rob.pos - waypoints[0])) > 0.0
                    clear_to_next = not any(
                        box.segment_intersects(rob.pos, waypoints[1], margin=rob.radius * 1.65)
                        for box in all_boxes
                    )
                    wp = waypoints[1] if (clear_to_next and (d0 < 0.08 or past_first)) else waypoints[0]
                else:
                    wp = waypoints[0]

            to_wp = wp - rob.pos
            wp_dist = float(np.linalg.norm(to_wp))
            attract = (to_wp / (wp_dist + 1e-6)) if wp_dist > 0.015 else np.zeros(2, dtype=np.float32)

            repulse = np.zeros(2, dtype=np.float32)
            for oid, other in env.robots.items():
                if oid == aid:
                    continue
                diff = rob.pos - other.pos
                d = float(np.linalg.norm(diff))
                safe = (rob.radius + other.radius) * 3.2
                if d < safe:
                    repulse += (diff / (d + 1e-6)) * (safe - d) * 14.0

            for _, h_pos, _, h_rad in env._all_circle_hazards():
                diff = rob.pos - h_pos
                d = float(np.linalg.norm(diff))
                safe = rob.radius + h_rad + 0.12
                if d < safe:
                    repulse += (diff / (d + 1e-6)) * (safe - d) * 18.0

            # Strong repulsion + inward-velocity projection near racks, closures, and walls
            wall_clear = rob.radius + 0.04
            hw, hh = env.layout.half_w, env.layout.half_h
            if rob.pos[0] > hw - wall_clear:
                repulse[0] -= (rob.pos[0] - (hw - wall_clear)) * 22.0
            elif rob.pos[0] < -hw + wall_clear:
                repulse[0] += ((-hw + wall_clear) - rob.pos[0]) * 22.0
            if rob.pos[1] > hh - wall_clear:
                repulse[1] -= (rob.pos[1] - (hh - wall_clear)) * 22.0
            elif rob.pos[1] < -hh + wall_clear:
                repulse[1] += ((-hh + wall_clear) - rob.pos[1]) * 22.0

            total = attract + repulse
            safe_rack = rob.radius + 0.035
            for box in all_boxes:
                cx = float(np.clip(rob.pos[0], box.min_x, box.max_x))
                cy = float(np.clip(rob.pos[1], box.min_y, box.max_y))
                diff = rob.pos - np.array([cx, cy], dtype=np.float32)
                d = float(np.linalg.norm(diff))
                if d < safe_rack:
                    normal = diff / (d + 1e-6)
                    inward = float(np.dot(total, normal))
                    if inward < 0.0:
                        total = total - normal * inward
                    total = total + normal * ((safe_rack - d) / 0.035) * 0.85

            nrm = float(np.linalg.norm(total))
            actions[aid] = (total / nrm * 0.95).astype(np.float32) if nrm > 1e-4 else np.zeros(2, dtype=np.float32)

            if self.comm_mode == "broadcast":
                recs = [oid for oid in env.active_agent_ids if oid != aid]
                comm_decisions[aid] = {"send": len(recs) > 0, "recipients": recs, "bytes": 48}
            else:
                comm_decisions[aid] = {"send": False, "recipients": [], "bytes": 0}

        return actions, comm_decisions
