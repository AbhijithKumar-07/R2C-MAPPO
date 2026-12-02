"""
WebSocket Connection Manager.
Manages real-time client subscriptions for `/ws/simulation` and `/ws/training`.
Handles asynchronous broadcasts and dead connection pruning.
"""

from typing import Dict, List, Set, Any
import json
import asyncio
from fastapi import WebSocket


class WebSocketManager:
    """
    Channel-based WebSocket subscription manager.
    Supports high-frequency broadcasting with automatic disconnect cleanup.
    """

    def __init__(self):
        # Active connections partitioned by channel name: e.g. "simulation", "training"
        self.active_channels: Dict[str, Set[WebSocket]] = {
            "simulation": set(),
            "training": set(),
        }
        self.lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket, channel: str) -> None:
        """Accepts WebSocket connection and assigns to channel."""
        await websocket.accept()
        async with self.lock:
            if channel not in self.active_channels:
                self.active_channels[channel] = set()
            self.active_channels[channel].add(websocket)

    async def disconnect(self, websocket: WebSocket, channel: str) -> None:
        """Removes a disconnected client from channel."""
        async with self.lock:
            if channel in self.active_channels:
                self.active_channels[channel].discard(websocket)

    async def broadcast_json(self, channel: str, message: Any) -> None:
        """
        Broadcasts JSON-serializable message to all subscribed clients in channel.
        Silently cleans up any client that dropped connection.
        """
        if channel not in self.active_channels:
            return

        async with self.lock:
            clients = list(self.active_channels[channel])

        if not clients:
            return

        payload = json.dumps(message)
        dead_clients: List[WebSocket] = []

        for client in clients:
            try:
                await client.send_text(payload)
            except Exception:
                dead_clients.append(client)

        if dead_clients:
            async with self.lock:
                for dead in dead_clients:
                    self.active_channels[channel].discard(dead)

    def get_client_count(self, channel: str) -> int:
        """Returns number of active client connections on channel."""
        return len(self.active_channels.get(channel, set()))


# Global singleton instance
ws_manager = WebSocketManager()
