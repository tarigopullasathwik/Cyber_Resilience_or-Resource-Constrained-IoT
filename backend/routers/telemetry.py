"""Live telemetry ingestion and streaming endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from .. import settings
from ..realtime import hub
from ..services import detection, telemetry

router = APIRouter(prefix="/api", tags=["telemetry"])


class TelemetryIngestRequest(BaseModel):
    # Free-form: device_id plus any numeric features.
    device_id: str | None = None
    device: str | None = None
    id: str | None = None
    features: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    measurements: dict[str, Any] | None = None
    values: dict[str, Any] | None = None
    timestamp: str | None = None
    ts: str | None = None
    time: str | None = None
    name: str | None = None
    type: str | None = None
    ip: str | None = None
    criticality: str | None = None
    metadata: dict[str, Any] | None = None


class HeartbeatRequest(BaseModel):
    device_id: str
    metadata: dict[str, Any] | None = None


class MqttConnectRequest(BaseModel):
    broker: str | None = None
    port: int | None = None
    topic: str | None = None
    username: str | None = None
    password: str | None = None
    tls: bool | None = None
    client_id: str | None = None


class AttachExperimentRequest(BaseModel):
    experiment_id: str | None = None


def _token(request) -> str | None:
    return request.headers.get("x-edgeguard-token") or request.query_params.get("token")


@router.post("/telemetry")
async def ingest(request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    try:
        return telemetry.ingest_one(payload, source="http", token=_token(request))
    except (telemetry.TelemetryError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/telemetry/batch")
async def ingest_batch(request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    try:
        return telemetry.ingest_batch(payload, source="http", token=_token(request))
    except (telemetry.TelemetryError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/telemetry/heartbeat")
async def heartbeat(request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    try:
        return telemetry.heartbeat(
            payload.get("device_id") or payload.get("device") or payload.get("id", ""),
            token=_token(request),
            metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
        )
    except (telemetry.TelemetryError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/telemetry/status")
def telemetry_status() -> dict[str, Any]:
    return telemetry.status()


@router.get("/telemetry/recent")
def telemetry_recent(limit: int = Query(default=100, ge=1, le=500), device_id: str | None = None) -> list[dict[str, Any]]:
    return telemetry.recent_events(limit, device_id)


@router.post("/telemetry/attach-experiment")
def attach_experiment(body: AttachExperimentRequest) -> dict[str, Any]:
    return telemetry.attach_experiment(body.experiment_id)


@router.get("/mqtt/status")
def mqtt_status() -> dict[str, Any]:
    return {"status": telemetry.mqtt_status(), "available": telemetry.mqtt_available()}


@router.post("/mqtt/connect")
def mqtt_connect(body: MqttConnectRequest) -> dict[str, Any]:
    return telemetry.mqtt_connect(body.model_dump(exclude_none=True))


@router.post("/mqtt/disconnect")
def mqtt_disconnect() -> dict[str, Any]:
    return telemetry.mqtt_disconnect()


@router.websocket("/ws/telemetry")
async def telemetry_socket(websocket: WebSocket) -> None:
    await hub.connect(websocket)
    try:
        await websocket.send_json({"type": "hello", "message": "EdgeGuard live telemetry stream"})
        await websocket.send_json({"type": "status", "status": telemetry.status()})
        while True:
            await asyncio.sleep(15)
            await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        hub.disconnect(websocket)
    finally:
        hub.disconnect(websocket)
