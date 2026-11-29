"""Real device registry.

Devices are never seeded or simulated. A device appears here only after an
explicit registration or a verified telemetry message/heartbeat. Connection
status is derived from ``last_seen`` rather than asserted.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .. import db, settings
from . import containment

CRITICALITIES = {"low", "medium", "high", "critical"}


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _connection_status(row: dict[str, Any]) -> str:
    last_seen = _parse_time(row.get("last_seen"))
    if last_seen is None:
        return "unknown"
    age = (datetime.now(timezone.utc) - last_seen).total_seconds()
    if age <= settings.DEVICE_STALE_SECONDS:
        return "connected"
    if age <= settings.DEVICE_STALE_SECONDS * 3:
        return "stale"
    return "offline"


def _record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "ip": row.get("ip"),
        "type": row.get("type") or "unknown",
        "criticality": row.get("criticality") or "medium",
        "status": row.get("status") or "UNKNOWN",
        "policy_level": row.get("policy_level", 0),
        "last_action": row.get("last_action"),
        "first_seen": row.get("first_seen"),
        "last_seen": row.get("last_seen"),
        "telemetry_count": row.get("telemetry_count", 0),
        "risk_score": row.get("risk_score", 0),
        "source": row.get("source") or "registry",
        "metadata": db.parse_json(row.get("metadata_json"), {}),
        "connection_status": _connection_status(row),
        "seconds_since_seen": _seconds_since(row.get("last_seen")),
    }


def _seconds_since(value: str | None) -> int | None:
    parsed = _parse_time(value)
    if parsed is None:
        return None
    return int((datetime.now(timezone.utc) - parsed).total_seconds())


def register(
    device_id: str,
    name: str | None = None,
    ip: str | None = None,
    device_type: str | None = None,
    criticality: str | None = None,
    metadata: dict[str, Any] | None = None,
    source: str = "registry",
) -> dict[str, Any]:
    device_id = (device_id or "").strip()
    if not device_id:
        raise ValueError("Device ID is required.")
    if criticality and criticality not in CRITICALITIES:
        raise ValueError(f"Criticality must be one of {sorted(CRITICALITIES)}.")
    existing = db.query_one("SELECT * FROM devices WHERE id = ?", (device_id,))
    now = db.utc_now()
    if existing:
        updates: dict[str, Any] = {}
        if name:
            updates["name"] = name
        if ip is not None:
            updates["ip"] = ip
        if device_type:
            updates["type"] = device_type
        if criticality:
            updates["criticality"] = criticality
        if metadata:
            merged = db.parse_json(existing.get("metadata_json"), {})
            merged.update(metadata)
            updates["metadata_json"] = db.as_json(merged)
        if updates:
            db.update("devices", device_id, updates)
        return _record(db.query_one("SELECT * FROM devices WHERE id = ?", (device_id,)))  # type: ignore[arg-type]
    record = {
        "id": device_id,
        "name": name or device_id,
        "ip": ip or "",
        "type": device_type or "unknown",
        "criticality": criticality or "medium",
        "status": "UNKNOWN",
        "policy_level": 0,
        "last_action": None,
        "last_seen": None,
        "baseline_json": db.as_json({}),
        "first_seen": now,
        "source": source,
        "metadata_json": db.as_json(metadata or {}),
        "risk_score": 0.0,
        "telemetry_count": 0,
    }
    db.insert("devices", record)
    return _record(record)


def touch(device_id: str, source: str = "telemetry", at: str | None = None) -> None:
    """Record that a device was seen and increment its telemetry count."""

    existing = db.query_one("SELECT id FROM devices WHERE id = ?", (device_id,))
    now = at or db.utc_now()
    if not existing:
        register(device_id, source=source)
    db.execute(
        "UPDATE devices SET last_seen = ?, status = 'ACTIVE', telemetry_count = "
        "COALESCE(telemetry_count, 0) + 1, source = COALESCE(source, ?) WHERE id = ?",
        (now, source, device_id),
    )


def set_risk(device_id: str, risk: float) -> None:
    db.execute("UPDATE devices SET risk_score = ? WHERE id = ?", (float(risk), device_id))


def list_devices() -> list[dict[str, Any]]:
    rows = db.query_all("SELECT * FROM devices ORDER BY last_seen DESC, id ASC")
    return [_record(row) for row in rows]


def get_device(device_id: str) -> dict[str, Any] | None:
    row = db.query_one("SELECT * FROM devices WHERE id = ?", (device_id,))
    if not row:
        return None
    device = _record(row)
    events = db.query_all(
        "SELECT * FROM telemetry_events WHERE device_id = ? ORDER BY received_at DESC LIMIT 80",
        (device_id,),
    )
    threats = db.query_all(
        "SELECT * FROM containment_events WHERE device_id = ? ORDER BY created_at DESC LIMIT 40",
        (device_id,),
    )
    device["telemetry_history"] = [
        {
            "id": event["id"],
            "received_at": event["received_at"],
            "device_timestamp": event["device_timestamp"],
            "source": event["source"],
            "score": event["score"],
            "stat_score": event["stat_score"],
            "if_score": event["if_score"],
            "threshold": event["threshold"],
            "severity": event["severity"],
            "is_anomalous": bool(event["is_anomalous"]),
            "features": db.parse_json(event["features_json"], {}),
            "metadata": db.parse_json(event["metadata_json"], {}),
        }
        for event in events
    ]
    device["threat_history"] = [
        {
            "id": event["id"],
            "created_at": event["created_at"],
            "action": event["action"],
            "severity": event["severity"],
            "risk": event["risk"],
            "status": event["status"],
            "reason": event["reason"],
            "verification": event["verification"],
        }
        for event in threats
    ]
    return device


def update_device(device_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    row = db.query_one("SELECT * FROM devices WHERE id = ?", (device_id,))
    if not row:
        raise ValueError("Device not found.")
    allowed = {"name", "ip", "type", "criticality", "metadata"}
    updates: dict[str, Any] = {}
    for key, value in patch.items():
        if key not in allowed:
            continue
        if key == "criticality" and value not in CRITICALITIES:
            raise ValueError(f"Criticality must be one of {sorted(CRITICALITIES)}.")
        if key == "metadata":
            current = db.parse_json(row.get("metadata_json"), {})
            current.update(value or {})
            updates["metadata_json"] = db.as_json(current)
        else:
            updates[key] = value
    if updates:
        db.update("devices", device_id, updates)
    return _record(db.query_one("SELECT * FROM devices WHERE id = ?", (device_id,)))  # type: ignore[arg-type]


def delete_device(device_id: str) -> None:
    row = db.query_one("SELECT telemetry_count FROM devices WHERE id = ?", (device_id,))
    if not row:
        raise ValueError("Device not found.")
    if int(row.get("telemetry_count") or 0) > 0:
        raise ValueError("Cannot delete a device that has received telemetry. Deactivate it instead.")
    db.execute("DELETE FROM devices WHERE id = ?", (device_id,))


def summary() -> dict[str, Any]:
    devices = list_devices()
    return {
        "total": len(devices),
        "connected": sum(1 for item in devices if item["connection_status"] == "connected"),
        "stale": sum(1 for item in devices if item["connection_status"] == "stale"),
        "offline": sum(1 for item in devices if item["connection_status"] == "offline"),
        "unknown": sum(1 for item in devices if item["connection_status"] == "unknown"),
        "telemetry_events": db.query_one("SELECT COUNT(*) AS n FROM telemetry_events")["n"],
        "anomalous_events": db.query_one(
            "SELECT COUNT(*) AS n FROM telemetry_events WHERE is_anomalous = 1"
        )["n"],
    }
