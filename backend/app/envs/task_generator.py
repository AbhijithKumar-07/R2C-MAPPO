"""
Dynamic Warehouse Order & Task Lifecycle Manager.
Generates initial and dynamically arriving pickup-and-delivery orders with priorities,
due times, loading/unloading durations, and throughput tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from backend.app.envs.geometry import Station, WarehouseLayout


@dataclass
class OrderTask:
    """Single pickup-to-delivery warehouse fulfillment order."""
    order_id: int
    pickup_station_id: str
    delivery_station_id: str
    pickup_pos: np.ndarray
    delivery_pos: np.ndarray
    priority: float = 1.0
    created_step: int = 0
    due_step: int = 100
    assigned_agent: Optional[str] = None
    phase: str = "QUEUED"  # QUEUED, TO_PICKUP, LOADING, TO_DELIVERY, UNLOADING, COMPLETED
    wait_timer: int = 0
    completion_step: Optional[int] = None

    @property
    def current_target_pos(self) -> np.ndarray:
        if self.phase in ("QUEUED", "TO_PICKUP", "LOADING"):
            return self.pickup_pos
        return self.delivery_pos

    @property
    def cargo_loaded(self) -> bool:
        return self.phase in ("TO_DELIVERY", "UNLOADING")


class TaskManager:
    """Manages order arrivals, assignment, pickup/delivery state transitions, and throughput."""

    def __init__(
        self,
        load_steps: int = 4,
        unload_steps: int = 4,
        order_arrival_prob: float = 0.08,
        urgent_prob: float = 0.25,
        max_queued_orders: int = 12,
        pickup_radius_tol: float = 0.095,
    ):
        self.load_steps = load_steps
        self.unload_steps = unload_steps
        self.order_arrival_prob = order_arrival_prob
        self.urgent_prob = urgent_prob
        self.max_queued_orders = max_queued_orders
        self.pickup_radius_tol = pickup_radius_tol

        self.order_counter: int = 1000
        self.pending_orders: List[OrderTask] = []
        self.agent_orders: Dict[str, OrderTask] = {}
        self.completed_orders: List[OrderTask] = []

    def reset(
        self,
        layout: WarehouseLayout,
        agent_ids: List[str],
        rng: np.random.Generator,
    ) -> None:
        self.order_counter = 1000
        self.pending_orders = []
        self.agent_orders = {}
        self.completed_orders = []

        for aid in agent_ids:
            order = self._spawn_order(layout, current_step=0, rng=rng)
            order.assigned_agent = aid
            order.phase = "TO_PICKUP"
            self.agent_orders[aid] = order

    def _spawn_order(
        self,
        layout: WarehouseLayout,
        current_step: int,
        rng: np.random.Generator,
    ) -> OrderTask:
        pickups = layout.pickup_stations
        deliveries = layout.delivery_stations
        p_st: Station = pickups[int(rng.integers(0, len(pickups)))]
        d_st: Station = deliveries[int(rng.integers(0, len(deliveries)))]
        self.order_counter += 1
        priority = 2.0 if float(rng.random()) < self.urgent_prob else 1.0
        due_offset = 60 if priority > 1.5 else 110
        return OrderTask(
            order_id=self.order_counter,
            pickup_station_id=p_st.id,
            delivery_station_id=d_st.id,
            pickup_pos=p_st.pos.copy(),
            delivery_pos=d_st.pos.copy(),
            priority=priority,
            created_step=current_step,
            due_step=current_step + due_offset,
            phase="QUEUED",
        )

    def step(
        self,
        current_step: int,
        layout: WarehouseLayout,
        agent_positions: Dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> Dict[str, Dict[str, bool]]:
        """
        Advances order arrivals and each robot's pickup/loading/delivery/unloading state machine.
        Returns per-agent events: {"picked_up": bool, "delivered": bool, "on_time": bool, "is_loading": bool}.
        """
        if len(self.pending_orders) < self.max_queued_orders and float(rng.random()) < self.order_arrival_prob:
            self.pending_orders.append(self._spawn_order(layout, current_step, rng))

        events: Dict[str, Dict[str, bool]] = {}
        for aid, pos in agent_positions.items():
            ev = {"picked_up": False, "delivered": False, "on_time": False, "is_loading": False}
            order = self.agent_orders.get(aid)
            if order is None:
                order = self._assign_next_order(aid, pos, layout, current_step, rng)
                self.agent_orders[aid] = order

            if order.phase == "LOADING":
                ev["is_loading"] = True
                order.wait_timer -= 1
                if order.wait_timer <= 0:
                    order.phase = "TO_DELIVERY"
                    ev["picked_up"] = True
            elif order.phase == "UNLOADING":
                ev["is_loading"] = True
                order.wait_timer -= 1
                if order.wait_timer <= 0:
                    order.phase = "COMPLETED"
                    order.completion_step = current_step
                    self.completed_orders.append(order)
                    ev["delivered"] = True
                    ev["on_time"] = current_step <= order.due_step
                    # Assign next order immediately
                    new_order = self._assign_next_order(aid, pos, layout, current_step, rng)
                    self.agent_orders[aid] = new_order
            elif order.phase == "TO_PICKUP":
                dist = float(np.linalg.norm(pos - order.pickup_pos))
                if dist <= self.pickup_radius_tol:
                    if self.load_steps > 0:
                        order.phase = "LOADING"
                        order.wait_timer = self.load_steps
                        ev["is_loading"] = True
                    else:
                        order.phase = "TO_DELIVERY"
                        ev["picked_up"] = True
            elif order.phase == "TO_DELIVERY":
                dist = float(np.linalg.norm(pos - order.delivery_pos))
                if dist <= self.pickup_radius_tol:
                    if self.unload_steps > 0:
                        order.phase = "UNLOADING"
                        order.wait_timer = self.unload_steps
                        ev["is_loading"] = True
                    else:
                        order.phase = "COMPLETED"
                        order.completion_step = current_step
                        self.completed_orders.append(order)
                        ev["delivered"] = True
                        ev["on_time"] = current_step <= order.due_step
                        new_order = self._assign_next_order(aid, pos, layout, current_step, rng)
                        self.agent_orders[aid] = new_order

            events[aid] = ev

        return events

    def _assign_next_order(
        self,
        aid: str,
        pos: np.ndarray,
        layout: WarehouseLayout,
        current_step: int,
        rng: np.random.Generator,
    ) -> OrderTask:
        if self.pending_orders:
            # Prefer urgent/nearest order
            best_idx = min(
                range(len(self.pending_orders)),
                key=lambda i: float(np.linalg.norm(pos - self.pending_orders[i].pickup_pos))
                / max(self.pending_orders[i].priority, 1.0),
            )
            order = self.pending_orders.pop(best_idx)
        else:
            order = self._spawn_order(layout, current_step, rng)
        order.assigned_agent = aid
        order.phase = "TO_PICKUP"
        return order

    @property
    def mean_completion_steps(self) -> float:
        if not self.completed_orders:
            return 0.0
        durations = [
            float((o.completion_step or o.created_step) - o.created_step)
            for o in self.completed_orders
        ]
        return float(np.mean(durations))
