"""
Procedural Warehouse Layout Generator & Validity Verifier.
Generates valid, connected, collision-free warehouse configurations across configurable
complexity presets with disjoint train/validation/test seed registries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.app.envs.geometry import (
    AisleSegment,
    NavigationGraph,
    RackBlock,
    Station,
    WarehouseLayout,
)


# Disjoint seed splits for layout generalization experiments
TRAIN_LAYOUT_SEEDS: List[int] = list(range(1000, 3000))
VAL_LAYOUT_SEEDS: List[int] = list(range(5000, 5500))
TEST_LAYOUT_SEEDS: List[int] = list(range(6000, 6500))


@dataclass
class LayoutConfig:
    """Configuration ranges for procedural warehouse generation."""
    preset: str = "medium"
    width_range: Tuple[float, float] = (2.0, 2.6)
    height_range: Tuple[float, float] = (1.8, 2.4)
    rack_rows_range: Tuple[int, int] = (2, 3)
    rack_cols_range: Tuple[int, int] = (2, 4)
    aisle_width_range: Tuple[float, float] = (0.24, 0.34)
    num_pickup_range: Tuple[int, int] = (3, 6)
    num_delivery_range: Tuple[int, int] = (2, 4)
    num_charging_range: Tuple[int, int] = (1, 2)
    max_agents: int = 8
    agent_radius: float = 0.04
    station_radius: float = 0.055
    min_aisle_clearance_factor: float = 3.0

    @classmethod
    def from_preset(cls, preset: str, max_agents: int = 8) -> LayoutConfig:
        p = preset.lower()
        if p == "small":
            return cls(
                preset="small",
                width_range=(1.8, 2.1),
                height_range=(1.6, 2.0),
                rack_rows_range=(1, 2),
                rack_cols_range=(2, 3),
                aisle_width_range=(0.26, 0.34),
                num_pickup_range=(2, 4),
                num_delivery_range=(2, 3),
                num_charging_range=(1, 1),
                max_agents=max_agents,
            )
        if p == "large":
            return cls(
                preset="large",
                width_range=(2.6, 3.4),
                height_range=(2.2, 3.0),
                rack_rows_range=(2, 4),
                rack_cols_range=(3, 5),
                aisle_width_range=(0.24, 0.32),
                num_pickup_range=(5, 8),
                num_delivery_range=(3, 5),
                num_charging_range=(2, 3),
                max_agents=max_agents,
            )
        if p == "bottleneck":
            return cls(
                preset="bottleneck",
                width_range=(2.0, 2.5),
                height_range=(1.8, 2.2),
                rack_rows_range=(2, 3),
                rack_cols_range=(3, 4),
                aisle_width_range=(0.18, 0.24),
                num_pickup_range=(4, 6),
                num_delivery_range=(2, 3),
                num_charging_range=(1, 2),
                max_agents=max_agents,
            )
        return cls(preset="medium", max_agents=max_agents)


def validate_layout(
    layout: WarehouseLayout,
    agent_radius: float = 0.04,
    min_aisle_clearance_factor: float = 3.0,
) -> Tuple[bool, List[str]]:
    """
    Validates geometric clearances, non-overlap, spawn safety, and nav-graph reachability.
    Returns (is_valid, reasons).
    """
    reasons: List[str] = []
    min_aisle = agent_radius * min_aisle_clearance_factor

    if layout.aisle_width < min_aisle:
        reasons.append(f"aisle_width {layout.aisle_width:.3f} < minimum {min_aisle:.3f}")

    hw, hh = layout.half_w, layout.half_h

    # 1. Rack bounds & pairwise overlap
    for i, r1 in enumerate(layout.racks):
        if r1.min_x < -hw + agent_radius or r1.max_x > hw - agent_radius:
            reasons.append(f"rack {r1.id} violates horizontal perimeter clearance")
        if r1.min_y < -hh + agent_radius or r1.max_y > hh - agent_radius:
            reasons.append(f"rack {r1.id} violates vertical perimeter clearance")
        for r2 in layout.racks[i + 1 :]:
            if r1.overlaps(r2, margin=min_aisle * 0.85):
                reasons.append(f"racks {r1.id} and {r2.id} overlap or violate aisle gap")

    # 2. Station validity
    if not layout.pickup_stations or not layout.delivery_stations:
        reasons.append("layout missing pickup or delivery stations")

    for st in layout.stations:
        x, y = float(st.pos[0]), float(st.pos[1])
        if abs(x) > hw - st.radius - 0.01 or abs(y) > hh - st.radius - 0.01:
            reasons.append(f"station {st.id} out of perimeter bounds")
        for r in layout.racks:
            if r.contains(x, y, margin=agent_radius * 0.8):
                reasons.append(f"station {st.id} overlaps rack {r.id}")

    # 3. Robot spawn safety
    if len(layout.spawns) < 2:
        reasons.append("insufficient robot spawns")
    for idx, sp in enumerate(layout.spawns):
        x, y = float(sp[0]), float(sp[1])
        if abs(x) > hw - agent_radius * 1.5 or abs(y) > hh - agent_radius * 1.5:
            reasons.append(f"spawn {idx} out of bounds")
        for r in layout.racks:
            if r.contains(x, y, margin=agent_radius * 1.1):
                reasons.append(f"spawn {idx} overlaps rack {r.id}")
        for other_idx in range(idx + 1, len(layout.spawns)):
            if float(np.linalg.norm(sp - layout.spawns[other_idx])) < agent_radius * 2.4:
                reasons.append(f"spawns {idx} and {other_idx} overlap")

    # 4. Navigation graph connectivity & rack-free edges
    nav = layout.nav_graph
    if len(nav.nodes) < 4:
        reasons.append("navigation graph has too few nodes")
    else:
        for u, nbrs in nav.edges.items():
            for v, _ in nbrs:
                if u < v:
                    for r in layout.racks:
                        if r.segment_intersects(nav.nodes[u], nav.nodes[v], margin=agent_radius * 0.4):
                            reasons.append(f"nav edge ({u},{v}) intersects rack {r.id}")
                            break

        critical_nodes = [s.access_node for s in layout.stations if s.access_node >= 0]
        critical_nodes.extend(nav.nearest_node(sp) for sp in layout.spawns)
        if not critical_nodes or not nav.is_fully_connected(critical_nodes):
            reasons.append("navigation graph is disconnected across stations/spawns")

    return len(reasons) == 0, reasons


class ProceduralLayoutGenerator:
    """
    Deterministic procedural generator for multi-aisle warehouse environments.
    Derives racks, aisles, stations, robot spawns, and A* navigation graphs from seed.
    """

    def __init__(self, config: Optional[LayoutConfig] = None):
        self.config = config or LayoutConfig()

    def generate(self, seed: int, max_attempts: int = 40) -> WarehouseLayout:
        """Generates a validated WarehouseLayout deterministically from `seed`."""
        last_reasons: List[str] = []
        for attempt in range(max_attempts):
            attempt_seed = int(seed) * 131 + attempt * 17
            layout = self._generate_candidate(attempt_seed, base_seed=seed)
            valid, reasons = validate_layout(
                layout,
                agent_radius=self.config.agent_radius,
                min_aisle_clearance_factor=self.config.min_aisle_clearance_factor,
            )
            if valid:
                return layout
            last_reasons = reasons

        raise RuntimeError(
            f"Failed to generate valid warehouse layout for seed={seed} after {max_attempts} attempts: {last_reasons}"
        )

    def _generate_candidate(self, rng_seed: int, base_seed: int) -> WarehouseLayout:
        rng = np.random.default_rng(rng_seed)
        cfg = self.config

        width = float(rng.uniform(*cfg.width_range))
        height = float(rng.uniform(*cfg.height_range))
        aisle_width = float(rng.uniform(*cfg.aisle_width_range))

        # Ensure aisle width meets minimum clearance
        aisle_width = max(aisle_width, cfg.agent_radius * (cfg.min_aisle_clearance_factor + 0.3))

        n_rows = int(rng.integers(cfg.rack_rows_range[0], cfg.rack_rows_range[1] + 1))
        n_cols = int(rng.integers(cfg.rack_cols_range[0], cfg.rack_cols_range[1] + 1))

        # Compute perimeter margins for docking, charging, and perimeter aisles
        perimeter_margin = max(aisle_width * 1.15, 0.28)
        dock_zone_h = max(aisle_width * 1.20, 0.30)

        interior_w = width - 2.0 * perimeter_margin
        interior_h = height - perimeter_margin - dock_zone_h

        # Adapt grid counts if layout is tight so racks remain non-degenerate
        min_rack_w = 0.14
        min_rack_h = 0.14
        while n_cols > 1 and (interior_w - (n_cols - 1) * aisle_width) / n_cols < min_rack_w:
            n_cols -= 1
        while n_rows > 1 and (interior_h - (n_rows - 1) * aisle_width) / n_rows < min_rack_h:
            n_rows -= 1

        rack_w = max(min_rack_w, (interior_w - (n_cols - 1) * aisle_width) / max(n_cols, 1))
        rack_h = max(min_rack_h, (interior_h - (n_rows - 1) * aisle_width) / max(n_rows, 1))

        # Horizontal & vertical corridor coordinates (completely derived from dimensions!)
        x_start = -width * 0.5 + perimeter_margin
        y_bottom = -height * 0.5 + perimeter_margin

        # Aisle centerlines: (n_cols + 1) vertical aisles and (n_rows + 1) horizontal aisles
        x_lines: List[float] = [-width * 0.5 + perimeter_margin * 0.5]
        racks: List[RackBlock] = []
        orientation_bias = "horizontal" if rack_w >= rack_h else "vertical"

        for c in range(n_cols):
            cell_left = x_start + c * (rack_w + aisle_width)
            cell_cx = cell_left + rack_w * 0.5
            # Slight deterministic jitter inside safe slack
            slack_x = min(0.02, aisle_width * 0.08)
            for r in range(n_rows):
                cell_bottom = y_bottom + r * (rack_h + aisle_width)
                cell_cy = cell_bottom + rack_h * 0.5
                jx = float(rng.uniform(-slack_x, slack_x))
                jy = float(rng.uniform(-slack_x, slack_x))
                racks.append(
                    RackBlock(
                        id=f"rack_{r}_{c}",
                        cx=cell_cx + jx,
                        cy=cell_cy + jy,
                        half_w=max(0.06, rack_w * 0.5 - slack_x * 1.1),
                        half_h=max(0.06, rack_h * 0.5 - slack_x * 1.1),
                        orientation=orientation_bias,
                    )
                )
            if c < n_cols - 1:
                x_lines.append(cell_left + rack_w + aisle_width * 0.5)
        x_lines.append(width * 0.5 - perimeter_margin * 0.5)

        y_lines: List[float] = [-height * 0.5 + perimeter_margin * 0.5]
        for r in range(n_rows - 1):
            cell_bottom = y_bottom + r * (rack_h + aisle_width)
            y_lines.append(cell_bottom + rack_h + aisle_width * 0.5)
        # Top docking corridor centerline
        y_lines.append(height * 0.5 - dock_zone_h * 0.5)

        # Build derived NavigationGraph at aisle intersections
        nav = NavigationGraph()
        grid_node_ids: Dict[Tuple[int, int], int] = {}
        for iy, y_val in enumerate(y_lines):
            for ix, x_val in enumerate(x_lines):
                grid_node_ids[(ix, iy)] = nav.add_node(np.array([x_val, y_val], dtype=np.float32))

        aisles: List[AisleSegment] = []
        # Horizontal aisle edges
        for iy, y_val in enumerate(y_lines):
            for ix in range(len(x_lines) - 1):
                u = grid_node_ids[(ix, iy)]
                v = grid_node_ids[(ix + 1, iy)]
                nav.add_edge(u, v)
            aisles.append(
                AisleSegment(
                    id=f"aisle_h_{iy}",
                    p1=np.array([x_lines[0], y_val], dtype=np.float32),
                    p2=np.array([x_lines[-1], y_val], dtype=np.float32),
                    width=aisle_width,
                    orientation="horizontal",
                )
            )

        # Vertical aisle edges
        for ix, x_val in enumerate(x_lines):
            for iy in range(len(y_lines) - 1):
                u = grid_node_ids[(ix, iy)]
                v = grid_node_ids[(ix, iy + 1)]
                nav.add_edge(u, v)
            aisles.append(
                AisleSegment(
                    id=f"aisle_v_{ix}",
                    p1=np.array([x_val, y_lines[0]], dtype=np.float32),
                    p2=np.array([x_val, y_lines[-1]], dtype=np.float32),
                    width=aisle_width,
                    orientation="vertical",
                )
            )

        stations: List[Station] = []

        # Pickup stations: placed adjacent to racks along valid aisle edges
        n_pickups = int(rng.integers(cfg.num_pickup_range[0], cfg.num_pickup_range[1] + 1))
        candidate_pickups: List[Tuple[np.ndarray, int]] = []
        for rack in racks:
            # Place pickup bays cleanly in adjacent aisles with safe clearance from rack edges
            clear = cfg.agent_radius * 2.1
            cand_positions = [
                np.array([rack.cx, rack.min_y - clear], dtype=np.float32),
                np.array([rack.cx, rack.max_y + clear], dtype=np.float32),
                np.array([rack.min_x - clear, rack.cy], dtype=np.float32),
                np.array([rack.max_x + clear, rack.cy], dtype=np.float32),
            ]
            for cp in cand_positions:
                if abs(cp[0]) < width * 0.5 - 0.12 and abs(cp[1]) < height * 0.5 - 0.12:
                    if not any(rk.contains(float(cp[0]), float(cp[1]), margin=cfg.agent_radius * 1.4) for rk in racks):
                        nearest_n = nav.nearest_node(cp)
                        if not any(rk.segment_intersects(cp, nav.nodes[nearest_n], margin=cfg.agent_radius * 0.3) for rk in racks):
                            candidate_pickups.append((cp, nearest_n))

        rng.shuffle(candidate_pickups)
        for idx in range(min(n_pickups, len(candidate_pickups))):
            pos, anchor = candidate_pickups[idx]
            # Avoid clustering pickups too tightly
            if any(float(np.linalg.norm(pos - s.pos)) < 0.22 for s in stations):
                continue
            acc_node = nav.add_node(pos)
            nav.add_edge(acc_node, anchor)
            stations.append(
                Station(
                    id=f"pickup_{len([s for s in stations if s.station_type == 'pickup'])}",
                    station_type="pickup",
                    pos=pos,
                    radius=cfg.station_radius,
                    label=f"RACK {len([s for s in stations if s.station_type == 'pickup']) + 1:02d}",
                    access_node=acc_node,
                )
            )

        # Fallback if spacing filtered too many
        if not any(s.station_type == "pickup" for s in stations) and candidate_pickups:
            pos, anchor = candidate_pickups[0]
            acc_node = nav.add_node(pos)
            nav.add_edge(acc_node, anchor)
            stations.append(
                Station(
                    id="pickup_0",
                    station_type="pickup",
                    pos=pos,
                    radius=cfg.station_radius,
                    label="RACK 01",
                    access_node=acc_node,
                )
            )

        # Delivery docks along the top docking corridor
        n_deliveries = int(rng.integers(cfg.num_delivery_range[0], cfg.num_delivery_range[1] + 1))
        top_y = height * 0.5 - dock_zone_h * 0.35
        xs_delivery = np.linspace(x_lines[0], x_lines[-1], n_deliveries + 2)[1:-1]
        for idx, dx in enumerate(xs_delivery):
            d_pos = np.array([float(dx), top_y], dtype=np.float32)
            # Connect to closest top-aisle node without crossing racks
            top_nodes = [grid_node_ids[(ix, len(y_lines) - 1)] for ix in range(len(x_lines))]
            anchor = min(top_nodes, key=lambda nid: float(np.linalg.norm(nav.nodes[nid] - d_pos)))
            acc_node = nav.add_node(d_pos)
            nav.add_edge(acc_node, anchor)
            stations.append(
                Station(
                    id=f"delivery_{idx}",
                    station_type="delivery",
                    pos=d_pos,
                    radius=cfg.station_radius,
                    label=f"DOCK {idx + 1:02d}",
                    access_node=acc_node,
                )
            )

        # Charging bays along bottom/left perimeter
        n_charging = int(rng.integers(cfg.num_charging_range[0], cfg.num_charging_range[1] + 1))
        bot_y = -height * 0.5 + perimeter_margin * 0.35
        xs_charge = np.linspace(x_lines[0], x_lines[-1], n_charging + 2)[1:-1]
        for idx, cx in enumerate(xs_charge):
            c_pos = np.array([float(cx), bot_y], dtype=np.float32)
            bot_nodes = [grid_node_ids[(ix, 0)] for ix in range(len(x_lines))]
            anchor = min(bot_nodes, key=lambda nid: float(np.linalg.norm(nav.nodes[nid] - c_pos)))
            acc_node = nav.add_node(c_pos)
            nav.add_edge(acc_node, anchor)
            stations.append(
                Station(
                    id=f"charging_{idx}",
                    station_type="charging",
                    pos=c_pos,
                    radius=cfg.station_radius,
                    label=f"CHG {idx + 1:02d}",
                    access_node=acc_node,
                )
            )

        # Robot spawn positions sampled from free aisle intersections & corridor midpoints
        spawn_candidates: List[np.ndarray] = []
        for nid, npos in enumerate(nav.nodes):
            if any(rk.contains(float(npos[0]), float(npos[1]), margin=cfg.agent_radius * 1.2) for rk in racks):
                continue
            if any(float(np.linalg.norm(npos - st.pos)) < cfg.station_radius + cfg.agent_radius * 1.5 for st in stations):
                continue
            spawn_candidates.append(npos.copy())

        # Also add corridor edge midpoints so we always have >= max_agents spawns
        for u, nbrs in nav.edges.items():
            for v, _ in nbrs:
                if u < v:
                    mid = 0.5 * (nav.nodes[u] + nav.nodes[v])
                    if not any(rk.contains(float(mid[0]), float(mid[1]), margin=cfg.agent_radius * 1.2) for rk in racks):
                        if not any(float(np.linalg.norm(mid - st.pos)) < cfg.station_radius + cfg.agent_radius * 1.5 for st in stations):
                            spawn_candidates.append(mid)

        rng.shuffle(spawn_candidates)
        spawns: List[np.ndarray] = []
        for cand in spawn_candidates:
            if all(float(np.linalg.norm(cand - sp)) >= cfg.agent_radius * 2.8 for sp in spawns):
                spawns.append(cand)
                if len(spawns) >= cfg.max_agents:
                    break

        # Static obstacle candidate locations (off main spawn & station points)
        obstacle_spawns: List[np.ndarray] = []
        for cand in spawn_candidates[len(spawns) :]:
            if all(float(np.linalg.norm(cand - sp)) >= 0.20 for sp in spawns) and all(
                float(np.linalg.norm(cand - obs)) >= 0.22 for obs in obstacle_spawns
            ):
                obstacle_spawns.append(cand)
                if len(obstacle_spawns) >= 6:
                    break

        return WarehouseLayout(
            seed=base_seed,
            preset=cfg.preset,
            width=width,
            height=height,
            aisle_width=aisle_width,
            racks=racks,
            aisles=aisles,
            stations=stations,
            spawns=spawns,
            obstacle_spawns=obstacle_spawns,
            nav_graph=nav,
        )
