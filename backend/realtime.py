"""WebSocket fan-out for live telemetry.

A single hub is shared by the ingestion layer (possibly a background MQTT
thread) and the browser sockets. No telemetry is synthesised here: broadcasts
only ever carry events that were actually received and stored.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from fastapi import WebSocket


class TelemetryHub:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def connections(self) -> int:
        with self._lock:
            return len(self._connections)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        with self._lock:
            self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        with self._lock:
            self._connections.discard(websocket)

    async def _send_all(self, message: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._connections)
        dead: list[WebSocket] = []
        for websocket in targets:
            try:
                await websocket.send_json(message)
            except Exception:  # noqa: BLE001 - a closed socket must not break fan-out
                dead.append(websocket)
        if dead:
            with self._lock:
                for websocket in dead:
                    self._connections.discard(websocket)

    def broadcast(self, message: dict[str, Any]) -> None:
        """Thread-safe broadcast from sync code (MQTT callbacks, HTTP handlers)."""

        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_all(message), loop)
        except RuntimeError:
            return

    def broadcast_event(self, event: dict[str, Any]) -> None:
        self.broadcast({"type": "telemetry", "event": event})

    def broadcast_status(self, status: dict[str, Any]) -> None:
        self.broadcast({"type": "status", "status": status})


hub = TelemetryHub()


def encode(message: dict[str, Any]) -> str:
    return json.dumps(message, default=str)
