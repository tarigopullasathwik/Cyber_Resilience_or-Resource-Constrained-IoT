"""Device registry endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services import devices as device_registry

router = APIRouter(prefix="/api", tags=["devices"])


class RegisterRequest(BaseModel):
    device_id: str = Field(min_length=1, max_length=128)
    name: str | None = None
    ip: str | None = None
    type: str | None = None
    criticality: str | None = None
    metadata: dict[str, Any] | None = None


class UpdateRequest(BaseModel):
    name: str | None = None
    ip: str | None = None
    type: str | None = None
    criticality: str | None = None
    metadata: dict[str, Any] | None = None


@router.get("/devices")
def list_devices() -> list[dict[str, Any]]:
    return device_registry.list_devices()


@router.get("/devices/summary")
def device_summary() -> dict[str, Any]:
    return device_registry.summary()


@router.post("/devices/register", status_code=201)
def register(body: RegisterRequest) -> dict[str, Any]:
    try:
        return device_registry.register(
            body.device_id, name=body.name, ip=body.ip,
            device_type=body.type, criticality=body.criticality,
            metadata=body.metadata, source="registry",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/devices/{device_id}")
def get_device(device_id: str) -> dict[str, Any]:
    device = device_registry.get_device(device_id)
    if not device:
        raise HTTPException(status_code=404, detail="Device not found.")
    return device


@router.patch("/devices/{device_id}")
def update_device(device_id: str, body: UpdateRequest) -> dict[str, Any]:
    try:
        return device_registry.update_device(device_id, body.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/devices/{device_id}", status_code=204)
def delete_device(device_id: str) -> None:
    try:
        device_registry.delete_device(device_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
