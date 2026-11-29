"""Live telemetry ingestion, persistence and streaming detection.

Only messages that arrive through the HTTP or MQTT endpoints are processed.
No synthetic traffic is generated; when nothing is connected the status endpoint
reports ``waiting_for_telemetry`` honestly.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from typing import Any

from .. import db, settings
from ..realtime import hub
from . import devices as device_registry
from . import detection as detection_engine

NUMERIC_KEY = re.compile(r"^(metrics|features)$", re.I)


class TelemetryError(ValueError):
    pass


def _now() -> str:
    return db.utc_now()


def _coerce_features(payload: dict[str, Any]) -> dict[str, float]:
    """Accept ``features``/``metrics`` objects or top-level numeric fields."""

    features: dict[str, float] = {}
    for key in ("features", "metrics", "measurements", "values"):
        value = payload.get(key)
        if isinstance(value, dict):
            for field, number in value.items():
                try:
                    numeric = float(number)
                except (TypeError, ValueError):
                    continue
                if numeric == numeric:  # not NaN
                    features[str(field)] = numeric
            if features:
                return features
    reserved = {
        "device_id", "device", "id", "timestamp", "time", "ts", "received_at",
        "name", "type", "ip", "criticality", "metadata", "source", "experiment_id",
        "token", "auth", "severity", "features", "metrics", "measurements", "values",
    }
    for key, value in payload.items():
        if key.lower() in reserved or key.lower().startswith("_"):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric == numeric:
            features[str(key)] = numeric
    return features


def _validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TelemetryError("Telemetry payload must be a JSON object.")
    device_id = payload.get("device_id") or payload.get("device") or payload.get("id")
    device_id = str(device_id).strip() if device_id is not None else ""
    if not device_id:
        raise TelemetryError("device_id is required.")
    if len(device_id) > 128:
        raise TelemetryError("device_id is too long.")
    features = _coerce_features(payload)
    if not features:
        raise TelemetryError(
            "No numeric feature values were found. Send them under 'features' or 'metrics', "
            "or as top-level numeric fields."
        )
    criticality = payload.get("criticality")
    if criticality is not None and str(criticality).lower() not in device_registry.CRITICALITIES:
        raise TelemetryError(
            f"criticality must be one of {sorted(device_registry.CRITICALITIES)}."
        )
    timestamp = payload.get("timestamp") or payload.get("ts") or payload.get("time")
    timestamp = str(timestamp).strip() if timestamp is not None else None
    return {
        "device_id": device_id,
        "timestamp": timestamp,
        "features": features,
        "name": payload.get("name") or payload.get("device_name"),
        "ip": payload.get("ip") or payload.get("ip_address"),
        "device_type": payload.get("type") or payload.get("device_type"),
        "criticality": criticality,
        "metadata": payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
        "source": payload.get("source"),
    }


def _check_token(token: str | None) -> None:
    if settings.INGEST_TOKEN and token != settings.INGEST_TOKEN:
        raise TelemetryError("Invalid or missing ingestion token.")


def ingest_one(payload: Any, source: str = "http", token: str | None = None) -> dict[str, Any]:
    _check_token(token)
    validated = _validate_payload(payload)
    device_id = validated["device_id"]

    device_registry.register(
        device_id,
        name=validated["name"],
        ip=validated["ip"],
        device_type=validated["device_type"],
        criticality=validated["criticality"],
        metadata=validated["metadata"],
        source="telemetry",
    )
    device_registry.touch(device_id, source=source)

    result = detection_engine.detector.observe(
        device_id=device_id,
        features=validated["features"],
        criticality=validated["criticality"] or _device_criticality(device_id),
    )
    now = _now()
    event_id = db.new_id("te_")
    db.insert(
        "telemetry_events",
        {
            "id": event_id,
            "device_id": device_id,
            "received_at": now,
            "device_timestamp": validated["timestamp"],
            "source": source,
            "features_json": db.as_json(validated["features"]),
            "score": result["score"],
            "stat_score": result["stat_score"],
            "if_score": result["if_score"],
            "threshold": result["threshold"],
            "severity": result["severity"],
            "is_anomalous": int(bool(result["is_anomalous"])),
            "quarantined": 0,
            "metadata_json": db.as_json(
                {
                    "result": {key: value for key, value in result.items()
                               if key not in {"features"}},
                    "contributions": result.get("contributions", {}),
                    "observations": result.get("observations"),
                    "warming_up": result.get("warming_up"),
                    "missing_features": result.get("missing_features"),
                }
            ),
        },
    )
    if result.get("score") is not None:
        device_registry.set_risk(device_id, float(result["score"]))
    if result.get("is_anomalous"):
        try:
            from . import containment

            containment.queue_event_from_telemetry(device_id, result, event_id)
        except Exception:  # noqa: BLE001 - detection must not fail because of containment
            pass

    event = {
        "id": event_id,
        "device_id": device_id,
        "received_at": now,
        "device_timestamp": validated["timestamp"],
        "source": source,
        "features": validated["features"],
        "score": result["score"],
        "stat_score": result["stat_score"],
        "if_score": result["if_score"],
        "threshold": result["threshold"],
        "severity": result["severity"],
        "is_anomalous": bool(result["is_anomalous"]),
        "status": result["status"],
        "warming_up": result.get("warming_up", False),
        "warmup_remaining": result.get("warmup_remaining", 0),
        "contributions": result.get("contributions", {}),
        "observations": result.get("observations"),
        "missing_features": result.get("missing_features", 0),
    }
    hub.broadcast_event(event)
    return event


def ingest_batch(payload: Any, source: str = "http", token: str | None = None) -> dict[str, Any]:
    _check_token(token)
    if not isinstance(payload, dict):
        raise TelemetryError("Batch payload must be a JSON object.")
    events = payload.get("events") or payload.get("messages")
    if not isinstance(events, list):
        raise TelemetryError("Batch payload must contain an 'events' array.")
    if len(events) > 1000:
        raise TelemetryError("A batch may contain at most 1000 events.")
    ingested: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, item in enumerate(events):
        try:
            ingested.append(ingest_one(item, source=source, token=None))
        except (TelemetryError, ValueError) as exc:
            errors.append({"index": index, "error": str(exc)})
    return {
        "accepted": len(ingested),
        "rejected": len(errors),
        "events": ingested,
        "errors": errors[:25],
    }


def heartbeat(device_id: str, token: str | None = None, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    _check_token(token)
    device_id = (device_id or "").strip()
    if not device_id:
        raise TelemetryError("device_id is required.")
    device_registry.register(device_id, metadata=metadata, source="heartbeat")
    device_registry.touch(device_id, source="heartbeat")
    return {
        "device_id": device_id,
        "status": "ok",
        "received_at": _now(),
        "connection_status": "connected",
    }


def recent_events(limit: int = 100, device_id: str | None = None) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit or 100), 500))
    if device_id:
        rows = db.query_all(
            "SELECT * FROM telemetry_events WHERE device_id = ? ORDER BY received_at DESC LIMIT ?",
            (device_id, limit),
        )
    else:
        rows = db.query_all(
            "SELECT * FROM telemetry_events ORDER BY received_at DESC LIMIT ?", (limit,)
        )
    return [
        {
            "id": row["id"],
            "device_id": row["device_id"],
            "received_at": row["received_at"],
            "device_timestamp": row["device_timestamp"],
            "source": row["source"],
            "score": row["score"],
            "stat_score": row["stat_score"],
            "if_score": row["if_score"],
            "threshold": row["threshold"],
            "severity": row["severity"],
            "is_anomalous": bool(row["is_anomalous"]),
            "features": db.parse_json(row["features_json"], {}),
            "metadata": db.parse_json(row["metadata_json"], {}),
        }
        for row in rows
    ]


def status() -> dict[str, Any]:
    total = db.query_one("SELECT COUNT(*) AS n FROM telemetry_events")["n"]
    last = db.query_one(
        "SELECT received_at FROM telemetry_events ORDER BY received_at DESC LIMIT 1"
    )
    anomalous = db.query_one(
        "SELECT COUNT(*) AS n FROM telemetry_events WHERE is_anomalous = 1"
    )["n"]
    devices = device_registry.list_devices()
    connected = sum(1 for item in devices if item["connection_status"] == "connected")
    return {
        "status": "connected" if total > 0 else "waiting_for_telemetry",
        "message": (
            "Telemetry is being received."
            if total > 0
            else "Waiting for telemetry. Send device data to /api/telemetry or configure MQTT."
        ),
        "ingestion_token_required": bool(settings.INGEST_TOKEN),
        "total_events": total,
        "anomalous_events": anomalous,
        "last_event_at": last["received_at"] if last else None,
        "devices": len(devices),
        "connected_devices": connected,
        "detector": detection_engine.detector.describe(),
        "mqtt": mqtt_status(),
    }


def _device_criticality(device_id: str) -> str:
    row = db.query_one("SELECT criticality FROM devices WHERE id = ?", (device_id,))
    return row["criticality"] if row else "medium"


def attach_experiment(experiment_id: str | None) -> dict[str, Any]:
    return detection_engine.detector.attach_experiment(experiment_id)


# --------------------------------------------------------------------------- MQTT
_mqtt_client: Any = None
_mqtt_status: dict[str, Any] = {"state": "disconnected", "reason": None}
_mqtt_lock = threading.Lock()


def mqtt_status() -> dict[str, Any]:
    with _mqtt_lock:
        return dict(_mqtt_status)


def mqtt_available() -> bool:
    try:
        import paho.mqtt.client  # noqa: F401

        return True
    except ImportError:
        return False


def mqtt_connect(config: dict[str, Any] | None = None) -> dict[str, Any]:
    global _mqtt_client
    if not mqtt_available():
        with _mqtt_lock:
            _mqtt_status = {
                "state": "unavailable",
                "reason": "paho-mqtt is not installed. pip install paho-mqtt",
            }
        return mqtt_status()
    import paho.mqtt.client as mqtt

    cfg = {
        "broker": (config or {}).get("broker") or settings.MQTT_BROKER,
        "port": int((config or {}).get("port") or settings.MQTT_PORT),
        "topic": (config or {}).get("topic") or settings.MQTT_TOPIC,
        "username": (config or {}).get("username", settings.MQTT_USERNAME),
        "password": (config or {}).get("password", settings.MQTT_PASSWORD),
        "tls": bool((config or {}).get("tls", settings.MQTT_TLS)),
        "client_id": (config or {}).get("client_id") or settings.MQTT_CLIENT_ID,
    }
    if not cfg["broker"]:
        with _mqtt_lock:
            _mqtt_status = {"state": "not_configured", "reason": "No MQTT broker URL configured."}
        return mqtt_status()

    def on_connect(client, userdata, flags, reason_code, properties=None):
        with _mqtt_lock:
            if reason_code == 0:
                _mqtt_status = {"state": "connected", "broker": cfg["broker"], "topic": cfg["topic"]}
            else:
                _mqtt_status = {"state": "error", "reason": f"Connect failed: {reason_code}"}
        if reason_code == 0:
            client.subscribe(cfg["topic"])

    def on_message(client, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8", errors="replace"))
        except (ValueError, UnicodeDecodeError):
            return
        try:
            ingest_one(payload, source="mqtt")
        except (TelemetryError, ValueError):
            return

    def on_disconnect(client, userdata, reason_code, properties=None):
        with _mqtt_lock:
            _mqtt_status = {"state": "disconnected", "reason": str(reason_code)}

    with _mqtt_lock:
        if _mqtt_client is not None:
            try:
                _mqtt_client.disconnect()
            except Exception:  # noqa: BLE001
                pass
        client = mqtt.Client(client_id=cfg["client_id"], protocol=mqtt.MQTTv5)
        if cfg["username"]:
            client.username_pw_set(cfg["username"], cfg["password"])
        if cfg["tls"]:
            import ssl

            client.tls_set(tls_version=ssl.PROTOCOL_TLS_CLIENT)
        client.on_connect = on_connect
        client.on_message = on_message
        client.on_disconnect = on_disconnect
        _mqtt_client = client
    try:
        client.connect_async(cfg["broker"], cfg["port"], keepalive=60)
        client.loop_start()
        with _mqtt_lock:
            _mqtt_status = {"state": "connecting", "broker": cfg["broker"], "topic": cfg["topic"]}
    except Exception as exc:  # noqa: BLE001
        with _mqtt_lock:
            _mqtt_status = {"state": "error", "reason": str(exc)}
    return mqtt_status()


def mqtt_disconnect() -> dict[str, Any]:
    global _mqtt_client
    with _mqtt_lock:
        client = _mqtt_client
        _mqtt_client = None
    if client is not None:
        try:
            client.loop_stop()
            client.disconnect()
        except Exception:  # noqa: BLE001
            pass
    with _mqtt_lock:
        _mqtt_status = {"state": "disconnected", "reason": None}
    return mqtt_status()
