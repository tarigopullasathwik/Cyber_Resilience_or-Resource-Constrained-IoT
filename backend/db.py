"""SQLite persistence layer.

A connection is opened per operation so the module is safe to use from the
FastAPI thread pool and from background training jobs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable

from . import settings

#: Devices that older versions inserted automatically. They were never backed by
#: real telemetry, so the registry migration removes them instead of presenting a
#: fabricated fleet.
LEGACY_SEEDED_DEVICE_IDS: tuple[str, ...] = tuple(f"D-{index:02d}" for index in range(1, 13))

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    parent_id TEXT,
    origin TEXT NOT NULL DEFAULT 'upload',
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    format TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    rows INTEGER NOT NULL DEFAULT 0,
    cols INTEGER NOT NULL DEFAULT 0,
    target_column TEXT,
    columns_json TEXT NOT NULL DEFAULT '[]',
    dtypes_json TEXT NOT NULL DEFAULT '{}',
    missing_json TEXT NOT NULL DEFAULT '{}',
    duplicates INTEGER NOT NULL DEFAULT 0,
    class_distribution_json TEXT NOT NULL DEFAULT '{}',
    target_candidates_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'ready',
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preprocess_runs (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    stats_json TEXT NOT NULL DEFAULT '{}',
    artifact_path TEXT NOT NULL,
    preprocessor_path TEXT NOT NULL,
    target_column TEXT,
    feature_names_json TEXT NOT NULL DEFAULT '[]',
    families_json TEXT NOT NULL DEFAULT '[]',
    train_rows INTEGER NOT NULL DEFAULT 0,
    val_rows INTEGER NOT NULL DEFAULT 0,
    test_rows INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    dataset_id TEXT,
    preprocess_id TEXT,
    model_name TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    curves_json TEXT NOT NULL DEFAULT '{}',
    confusion_json TEXT NOT NULL DEFAULT '{}',
    per_class_json TEXT NOT NULL DEFAULT '[]',
    per_family_json TEXT NOT NULL DEFAULT '[]',
    feature_importance_json TEXT NOT NULL DEFAULT '[]',
    artifact_path TEXT,
    preprocessor_path TEXT,
    predictions_path TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0,
    message TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS containment_events (
    id TEXT PRIMARY KEY,
    experiment_id TEXT,
    device_id TEXT NOT NULL,
    device_name TEXT,
    action TEXT NOT NULL,
    severity REAL NOT NULL DEFAULT 0,
    risk REAL NOT NULL DEFAULT 0,
    confidence REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    reason TEXT,
    before_score REAL,
    after_score REAL,
    verification TEXT,
    verification_detail TEXT,
    created_at TEXT NOT NULL,
    verified_at TEXT,
    released_at TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS devices (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    ip TEXT,
    type TEXT NOT NULL DEFAULT 'unknown',
    criticality TEXT NOT NULL DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'UNKNOWN',
    policy_level INTEGER NOT NULL DEFAULT 0,
    last_action TEXT,
    last_seen TEXT,
    baseline_json TEXT NOT NULL DEFAULT '{}',
    first_seen TEXT,
    source TEXT NOT NULL DEFAULT 'registry',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    risk_score REAL NOT NULL DEFAULT 0,
    telemetry_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS telemetry_events (
    id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    received_at TEXT NOT NULL,
    device_timestamp TEXT,
    source TEXT NOT NULL DEFAULT 'http',
    features_json TEXT NOT NULL DEFAULT '{}',
    score REAL,
    stat_score REAL,
    if_score REAL,
    threshold REAL,
    severity TEXT,
    is_anomalous INTEGER NOT NULL DEFAULT 0,
    quarantined INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_telemetry_device_time
    ON telemetry_events (device_id, received_at DESC);

CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    experiment_id TEXT,
    title TEXT NOT NULL,
    format TEXT NOT NULL DEFAULT 'pdf',
    path TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resource_samples (
    id TEXT PRIMARY KEY,
    experiment_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str = "") -> str:
    value = uuid.uuid4().hex[:18]
    return f"{prefix}{value}" if prefix else value


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _migrate(conn: sqlite3.Connection) -> None:
    """Additive migrations for databases created by earlier versions."""
    _ensure_column(conn, "datasets", "roles_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(conn, "datasets", "numeric_stats_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(conn, "datasets", "categorical_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(conn, "datasets", "validation_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(conn, "preprocess_runs", "labelled", "INTEGER NOT NULL DEFAULT 1")
    _ensure_column(conn, "devices", "first_seen", "TEXT")
    _ensure_column(conn, "devices", "source", "TEXT NOT NULL DEFAULT 'registry'")
    _ensure_column(conn, "devices", "metadata_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_column(conn, "devices", "risk_score", "REAL NOT NULL DEFAULT 0")
    _ensure_column(conn, "devices", "telemetry_count", "INTEGER NOT NULL DEFAULT 0")
    # Remove the fabricated fleet inserted by earlier versions. Devices with real
    # telemetry already have telemetry_count > 0 and are kept.
    placeholders = ", ".join("?" for _ in LEGACY_SEEDED_DEVICE_IDS)
    conn.execute(
        f"DELETE FROM devices WHERE id IN ({placeholders}) AND COALESCE(telemetry_count, 0) = 0",
        LEGACY_SEEDED_DEVICE_IDS,
    )


def init_db() -> None:
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
        conn.commit()


def query_all(sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def query_one(sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
    return dict(row) if row else None


def execute(sql: str, params: Iterable[Any] = ()) -> None:
    with connect() as conn:
        conn.execute(sql, tuple(params))
        conn.commit()


def insert(table: str, values: dict[str, Any]) -> dict[str, Any]:
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    with connect() as conn:
        conn.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values())
        )
        conn.commit()
    return values


def update(table: str, row_id: str, values: dict[str, Any]) -> None:
    assignments = ", ".join(f"{column} = ?" for column in values)
    with connect() as conn:
        conn.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), row_id)
        )
        conn.commit()


def as_json(value: Any) -> str:
    return json.dumps(value, default=str, allow_nan=False)


def parse_json(value: str | None, fallback: Any = None) -> Any:
    if not value:
        return fallback if fallback is not None else {}
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return fallback if fallback is not None else {}
