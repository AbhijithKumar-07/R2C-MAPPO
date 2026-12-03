"""
Warehouse Geometry and Derived Navigation Graph.
Provides rectangular rack blocks, stations, aisle segments, exact AABB/ray math,
and A* pathfinding over the layout-derived navigation graph (zero hard-coded lanes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import heapq
import math
import numpy as np


def _hypot2(a: np.ndarray, b: np.ndarray) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


@dataclass
class RackBlock:
    """Axis-aligned rectangular storage rack block."""
    id: str
    cx: float
    cy: float
    half_w: float
    half_h: float
    orientation: str = "horizontal"

    @property
    def min_x(self) -> float:
        return self.cx - self.half_w

    @property
    def max_x(self) -> float:
        return self.cx + self.half_w

    @property
    def min_y(self) -> float:
        return self.cy - self.half_h

    @property
    def max_y(self) -> float:
        return self.cy + self.half_h

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            (self.min_x - margin) <= x <= (self.max_x + margin)
            and (self.min_y - margin) <= y <= (self.max_y + margin)
        )

    def overlaps(self, other: RackBlock, margin: float = 0.0) -> bool:
        return not (
            (self.max_x + margin) <= other.min_x
            or (other.max_x + margin) <= self.min_x
            or (self.max_y + margin) <= other.min_y
            or (other.max_y + margin) <= self.min_y
        )

    def resolve_circle(self, pos: np.ndarray, radius: float) -> Tuple[np.ndarray, bool]:
        """
        Checks circle-vs-AABB collision and pushes circle out along minimum penetration axis.
        Returns (resolved_pos, collided).
        """
        px = float(pos[0])
        py = float(pos[1])
        min_x = self.cx - self.half_w
        max_x = self.cx + self.half_w
        min_y = self.cy - self.half_h
        max_y = self.cy + self.half_h
        closest_x = min_x if px < min_x else (max_x if px > max_x else px)
        closest_y = min_y if py < min_y else (max_y if py > max_y else py)
        dx = px - closest_x
        dy = py - closest_y
        dist_sq = dx * dx + dy * dy

        if dist_sq >= radius * radius:
            return pos, False

        out = pos.copy()
        if dist_sq > 1e-12:
            dist = math.sqrt(dist_sq)
            overlap = radius - dist
            out[0] = px + (dx / dist) * overlap
            out[1] = py + (dy / dist) * overlap
        else:
            # Circle center inside AABB: push out along nearest edge
            pen_left = abs(px - min_x)
            pen_right = abs(max_x - px)
            pen_bottom = abs(py - min_y)
            pen_top = abs(max_y - py)
            min_pen = min(pen_left, pen_right, pen_bottom, pen_top)
            if min_pen == pen_left:
                out[0] = min_x - radius
            elif min_pen == pen_right:
                out[0] = max_x + radius
            elif min_pen == pen_bottom:
                out[1] = min_y - radius
            else:
                out[1] = max_y + radius

        return out, True

    def segment_intersects(self, p1: np.ndarray, p2: np.ndarray, margin: float = 0.0) -> bool:
        """Slab intersection test for line segment [p1, p2] against expanded AABB."""
        d = p2 - p1
        tmin = 0.0
        tmax = 1.0
        bounds_min = [self.min_x - margin, self.min_y - margin]
        bounds_max = [self.max_x + margin, self.max_y + margin]

        for i in (0, 1):
            if abs(float(d[i])) < 1e-9:
                if float(p1[i]) < bounds_min[i] or float(p1[i]) > bounds_max[i]:
                    return False
            else:
                inv_d = 1.0 / float(d[i])
                t1 = (bounds_min[i] - float(p1[i])) * inv_d
                t2 = (bounds_max[i] - float(p1[i])) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return False
        return True

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray, max_range: float) -> float:
        """Exact ray-AABB intersection returning distance in [0, max_range]."""
        tmin = 0.0
        tmax = max_range
        bmin = (self.min_x, self.min_y)
        bmax = (self.max_x, self.max_y)

        for i in (0, 1):
            d_i = float(direction[i])
            o_i = float(origin[i])
            if abs(d_i) < 1e-9:
                if o_i < bmin[i] or o_i > bmax[i]:
                    return max_range
            else:
                inv_d = 1.0 / d_i
                t1 = (bmin[i] - o_i) * inv_d
                t2 = (bmax[i] - o_i) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return max_range

        return tmin if 0.0 <= tmin < max_range else max_range

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "cx": float(self.cx),
            "cy": float(self.cy),
            "half_w": float(self.half_w),
            "half_h": float(self.half_h),
            "orientation": self.orientation,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RackBlock:
        return cls(**data)


@dataclass
class Station:
    """Warehouse operational station: pickup rack, delivery dock, charging bay, or staging."""
    id: str
    station_type: str  # "pickup", "delivery", "charging", "staging"
    pos: np.ndarray
    radius: float
    label: str
    access_node: int = -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "station_type": self.station_type,
            "pos": [float(self.pos[0]), float(self.pos[1])],
            "radius": float(self.radius),
            "label": self.label,
            "access_node": int(self.access_node),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Station:
        return cls(
            id=data["id"],
            station_type=data["station_type"],
            pos=np.array(data["pos"], dtype=np.float32),
            radius=float(data["radius"]),
            label=data["label"],
            access_node=int(data.get("access_node", -1)),
        )


@dataclass
class AisleSegment:
    """Traversable corridor segment derived from generated warehouse layout."""
    id: str
    p1: np.ndarray
    p2: np.ndarray
    width: float
    orientation: str = "horizontal"
    is_one_way: bool = False
    direction: Tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "p1": [float(self.p1[0]), float(self.p1[1])],
            "p2": [float(self.p2[0]), float(self.p2[1])],
            "width": float(self.width),
            "orientation": self.orientation,
            "is_one_way": bool(self.is_one_way),
            "direction": [float(self.direction[0]), float(self.direction[1])],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AisleSegment:
        return cls(
            id=data["id"],
            p1=np.array(data["p1"], dtype=np.float32),
            p2=np.array(data["p2"], dtype=np.float32),
            width=float(data["width"]),
            orientation=data.get("orientation", "horizontal"),
            is_one_way=bool(data.get("is_one_way", False)),
            direction=tuple(data.get("direction", (0.0, 0.0))),  # type: ignore[arg-type]
        )


class NavigationGraph:
    """
    Layout-derived navigation graph enabling A* routing and layout connectivity validation.
    """

    def __init__(
        self,
        nodes: Optional[List[np.ndarray]] = None,
        edges: Optional[Dict[int, List[Tuple[int, float]]]] = None,
    ):
        self.nodes: List[np.ndarray] = nodes or []
        self.edges: Dict[int, List[Tuple[int, float]]] = edges or {}

    def add_node(self, pos: np.ndarray) -> int:
        idx = len(self.nodes)
        self.nodes.append(np.asarray(pos, dtype=np.float32))
        self.edges[idx] = []
        return idx

    def add_edge(self, u: int, v: int, directed: bool = False) -> None:
        dist = float(np.linalg.norm(self.nodes[u] - self.nodes[v]))
        if not any(nbr == v for nbr, _ in self.edges.get(u, [])):
            self.edges.setdefault(u, []).append((v, dist))
        if not directed and not any(nbr == u for nbr, _ in self.edges.get(v, [])):
            self.edges.setdefault(v, []).append((u, dist))

    def nearest_node(
        self,
        pos: np.ndarray,
        blocked_boxes: Optional[List[RackBlock]] = None,
        margin: float = 0.0,
    ) -> int:
        if not self.nodes:
            return -1
        px, py = float(pos[0]), float(pos[1])
        dists = [(math.hypot(float(n[0]) - px, float(n[1]) - py), i) for i, n in enumerate(self.nodes)]
        dists.sort(key=lambda pair: pair[0])
        if blocked_boxes:
            for _, nid in dists:
                if not any(b.segment_intersects(pos, self.nodes[nid], margin=margin) for b in blocked_boxes):
                    return nid
        return dists[0][1]

    def a_star(
        self,
        start_idx: int,
        goal_idx: int,
        blocked_boxes: Optional[List[RackBlock]] = None,
        margin: float = 0.0,
    ) -> List[int]:
        if start_idx < 0 or goal_idx < 0 or not self.nodes:
            return []
        if start_idx == goal_idx:
            return [start_idx]

        goal_pos = self.nodes[goal_idx]
        open_heap: List[Tuple[float, int]] = [(0.0, start_idx)]
        came_from: Dict[int, int] = {}
        g_score: Dict[int, float] = {start_idx: 0.0}
        closed: set[int] = set()

        while open_heap:
            _, curr = heapq.heappop(open_heap)
            if curr == goal_idx:
                path = [curr]
                while curr in came_from:
                    curr = came_from[curr]
                    path.append(curr)
                path.reverse()
                return path
            if curr in closed:
                continue
            closed.add(curr)

            for nbr, w in self.edges.get(curr, []):
                if nbr in closed:
                    continue
                if blocked_boxes:
                    p1, p2 = self.nodes[curr], self.nodes[nbr]
                    if any(box.segment_intersects(p1, p2, margin=margin) for box in blocked_boxes):
                        continue
                tentative_g = g_score[curr] + w
                if tentative_g < g_score.get(nbr, float("inf")):
                    came_from[nbr] = curr
                    g_score[nbr] = tentative_g
                    h = float(np.linalg.norm(self.nodes[nbr] - goal_pos))
                    heapq.heappush(open_heap, (tentative_g + h, nbr))

        return []

    def shortest_waypoints(
        self,
        start_pos: np.ndarray,
        goal_pos: np.ndarray,
        blocked_boxes: Optional[List[RackBlock]] = None,
        margin: float = 0.0,
    ) -> List[np.ndarray]:
        if not self.nodes:
            return [goal_pos]

        # Rank candidate start nodes by direct distance, preferring rack-free line-of-sight
        sx, sy = float(start_pos[0]), float(start_pos[1])
        all_dists = [(math.hypot(float(n[0]) - sx, float(n[1]) - sy), i) for i, n in enumerate(self.nodes)]
        all_dists.sort(key=lambda pair: pair[0])

        if blocked_boxes:
            clear_starts = [
                (d, i)
                for d, i in all_dists[:10]
                if not any(b.segment_intersects(start_pos, self.nodes[i], margin=margin) for b in blocked_boxes)
            ]
            start_cands = clear_starts[:4] if clear_starts else all_dists[:2]
        else:
            start_cands = all_dists[:4]

        g_idx = self.nearest_node(goal_pos, blocked_boxes=blocked_boxes, margin=margin)
        if g_idx < 0:
            return [goal_pos]
        g_node_pos = self.nodes[g_idx]
        gx, gy = float(g_node_pos[0]), float(g_node_pos[1])

        # Multi-source A* so the planner minimizes true (dist(start, u) + path(u -> g_idx))
        # and never detours into dead-end station access nodes.
        def _run_multi_astar(boxes: Optional[List[RackBlock]], box_margin: float) -> List[int]:
            open_heap: List[Tuple[float, int]] = []
            came_from: Dict[int, int] = {}
            g_score: Dict[int, float] = {}
            closed: set[int] = set()
            for d0, s_idx in start_cands:
                g_score[s_idx] = d0
                sn = self.nodes[s_idx]
                h0 = math.hypot(float(sn[0]) - gx, float(sn[1]) - gy)
                heapq.heappush(open_heap, (d0 + h0, s_idx))

            while open_heap:
                _, curr = heapq.heappop(open_heap)
                if curr == g_idx:
                    path = [curr]
                    while curr in came_from:
                        curr = came_from[curr]
                        path.append(curr)
                    path.reverse()
                    return path
                if curr in closed:
                    continue
                closed.add(curr)

                for nbr, w in self.edges.get(curr, []):
                    if nbr in closed:
                        continue
                    if boxes:
                        p1, p2 = self.nodes[curr], self.nodes[nbr]
                        if any(box.segment_intersects(p1, p2, margin=box_margin) for box in boxes):
                            continue
                    tentative_g = g_score[curr] + w
                    if tentative_g < g_score.get(nbr, float("inf")):
                        came_from[nbr] = curr
                        g_score[nbr] = tentative_g
                        nn = self.nodes[nbr]
                        h = math.hypot(float(nn[0]) - gx, float(nn[1]) - gy)
                        heapq.heappush(open_heap, (tentative_g + h, nbr))
            return []

        node_path = _run_multi_astar(blocked_boxes, margin)
        if not node_path and blocked_boxes:
            node_path = _run_multi_astar(None, 0.0)
        if not node_path:
            return [goal_pos]
        waypoints = [self.nodes[idx].copy() for idx in node_path]
        waypoints.append(goal_pos.copy())
        return waypoints

    def is_fully_connected(self, node_indices: List[int]) -> bool:
        if not node_indices or not self.nodes:
            return False
        start = node_indices[0]
        visited = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v, _ in self.edges.get(u, []):
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        return all(idx in visited for idx in node_indices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [[float(n[0]), float(n[1])] for n in self.nodes],
            "edges": {str(k): [[int(v), float(w)] for v, w in vals] for k, vals in self.edges.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NavigationGraph:
        nodes = [np.array(n, dtype=np.float32) for n in data.get("nodes", [])]
        edges = {int(k): [(int(v), float(w)) for v, w in vals] for k, vals in data.get("edges", {}).items()}
        return cls(nodes=nodes, edges=edges)


@dataclass
class WarehouseLayout:
    """Complete serialized procedural warehouse layout."""
    seed: int
    preset: str
    width: float
    height: float
    aisle_width: float
    racks: List[RackBlock] = field(default_factory=list)
    aisles: List[AisleSegment] = field(default_factory=list)
    stations: List[Station] = field(default_factory=list)
    spawns: List[np.ndarray] = field(default_factory=list)
    obstacle_spawns: List[np.ndarray] = field(default_factory=list)
    nav_graph: NavigationGraph = field(default_factory=NavigationGraph)

    @property
    def half_w(self) -> float:
        return self.width * 0.5

    @property
    def half_h(self) -> float:
        return self.height * 0.5

    @property
    def pickup_stations(self) -> List[Station]:
        return [s for s in self.stations if s.station_type == "pickup"]

    @property
    def delivery_stations(self) -> List[Station]:
        return [s for s in self.stations if s.station_type == "delivery"]

    @property
    def charging_stations(self) -> List[Station]:
        return [s for s in self.stations if s.station_type == "charging"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": int(self.seed),
            "preset": self.preset,
            "width": float(self.width),
            "height": float(self.height),
            "aisle_width": float(self.aisle_width),
            "racks": [r.to_dict() for r in self.racks],
            "aisles": [a.to_dict() for a in self.aisles],
            "stations": [s.to_dict() for s in self.stations],
            "spawns": [[float(p[0]), float(p[1])] for p in self.spawns],
            "obstacle_spawns": [[float(p[0]), float(p[1])] for p in self.obstacle_spawns],
            "nav_graph": self.nav_graph.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WarehouseLayout:
        return cls(
            seed=int(data["seed"]),
            preset=data["preset"],
            width=float(data["width"]),
            height=float(data["height"]),
            aisle_width=float(data["aisle_width"]),
            racks=[RackBlock.from_dict(r) for r in data.get("racks", [])],
            aisles=[AisleSegment.from_dict(a) for a in data.get("aisles", [])],
            stations=[Station.from_dict(s) for s in data.get("stations", [])],
            spawns=[np.array(p, dtype=np.float32) for p in data.get("spawns", [])],
            obstacle_spawns=[np.array(p, dtype=np.float32) for p in data.get("obstacle_spawns", [])],
            nav_graph=NavigationGraph.from_dict(data.get("nav_graph", {})),
        )
