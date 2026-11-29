"""Dataset services: upload, profiling, versioning, preview and Kaggle import."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import db, settings
from ..jobs import Job
from . import kaggle

SUPPORTED_SUFFIXES = {".csv", ".parquet", ".json", ".jsonl", ".ndjson"}
JSON_SUFFIXES = {".json", ".jsonl", ".ndjson"}

#: Role keys the platform understands. ``label`` is the target column; the rest
#: identify devices and traffic endpoints so profiling, per-device baselines and
#: live ingestion can use them when they exist.
ROLE_FIELDS = (
    "label", "device_id", "timestamp", "source_ip", "destination_ip",
    "source_port", "destination_port", "protocol",
)
ROLE_PATTERNS: dict[str, re.Pattern[str]] = {
    "device_id": re.compile(r"(^device([_ ]?id)?$|device.?id|sensor.?id|node.?id|^host$|^client.?id$)", re.I),
    "timestamp": re.compile(r"(timestamp|^time$|^ts$|datetime|event.?time|@timestamp)", re.I),
    "source_ip": re.compile(r"(src|source).?(ip|addr)|^saddr$|^ip\.src$", re.I),
    "destination_ip": re.compile(r"(dst|dest|destination).?(ip|addr)|^daddr$|^ip\.dst$", re.I),
    "source_port": re.compile(r"(src|source).?port|^sport$", re.I),
    "destination_port": re.compile(r"(dst|dest|destination).?port|^dport$", re.I),
    "protocol": re.compile(r"^protocol$|proto(col)?\.?name", re.I),
}
TARGET_HINTS = re.compile(
    r"(^label$|label|attack|^class$|class_|category|^target$|malicious|^type$|anomaly|^normal$)", re.I
)
IDENTIFIER_HINT = re.compile(r"(^id$|_id$|^id_|flow.?id|session.?id|src.?ip|dst.?ip|source|destination)", re.I)

KAGGLE_PRESETS: list[dict[str, str]] = [
    {
        "key": "edgeiiotset",
        "label": "Edge-IIoTset",
        "slug": "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot",
        "url": "https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot",
        "description": "IoT/IIoT telemetry with multiple attack families and a Label column.",
        "target_hint": "Label",
    },
    {
        "key": "ciciot2023",
        "label": "CICIoT2023",
        "slug": "akashdogra/cic-iot-2023",
        "url": "https://www.kaggle.com/datasets/akashdogra/cic-iot-2023",
        "description": "CIC IoT 2023 flow features with a multi-class attack label.",
        "target_hint": "label",
    },
    {
        "key": "toniot",
        "label": "ToN_IoT",
        "slug": "arnobbhowmik/ton-iot-network-dataset",
        "url": "https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset",
        "description": "ToN-IoT network records covering normal traffic and attack categories.",
        "target_hint": "type",
    },
]

BENIGN_TOKENS = {
    "benign", "normal", "normal traffic", "benign traffic", "legitimate", "legit",
    "no attack", "no_attack", "none", "0", "0.0", "false", "clean",
}


class DatasetError(ValueError):
    """A dataset problem that should be shown to the user as a 4xx response."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem or "dataset"


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.ndarray,)):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _serialize_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        records.append({str(key): _json_value(value) for key, value in record.items()})
    return records


def _read_head(path: Path, fmt: str, limit: int) -> pd.DataFrame:
    if fmt == "parquet":
        return pd.read_parquet(path).head(limit)
    return pd.read_csv(path, nrows=limit, low_memory=False)


def _json_to_csv(source: Path, destination: Path) -> None:
    """Convert a JSON/JSONL upload into a CSV file the pipeline already supports.

    Accepts a list of objects, a single object, ``{"data": [...]}`` (common in
    exported IoT telemetry) and newline-delimited JSON. Anything else is rejected
    with a readable message rather than guessed at.
    """

    records: Any
    try:
        if source.suffix.lower() in {".jsonl", ".ndjson"}:
            records = []
            for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except ValueError as exc:
                    raise DatasetError(
                        f"Malformed JSON on line {line_number} of {source.name}: {exc.msg}"
                    ) from exc
        else:
            records = json.loads(source.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise DatasetError("The JSON file is not valid UTF-8 text.") from exc
    except ValueError as exc:
        raise DatasetError(f"Malformed JSON: {getattr(exc, 'msg', str(exc))}") from exc

    if isinstance(records, dict):
        for key in ("data", "records", "rows", "items"):
            if isinstance(records.get(key), list):
                records = records[key]
                break
        else:
            records = [records]
    if not isinstance(records, list) or not records:
        raise DatasetError("The JSON file must contain a non-empty array of objects.")
    if not all(isinstance(item, dict) for item in records):
        raise DatasetError(
            "JSON records must be objects with named fields so columns can be inferred."
        )
    frame = pd.json_normalize(records)
    if frame.empty or frame.shape[1] == 0:
        raise DatasetError("The JSON file produced no usable columns.")
    frame.to_csv(destination, index=False)


def _validate_frame(frame: pd.DataFrame, fmt: str) -> dict[str, Any]:
    """Cheap structural validation reported alongside the profile."""

    columns = [str(column) for column in frame.columns]
    duplicates = sorted({column for column in columns if columns.count(column) > 1})
    all_missing = [column for column in frame.columns if frame[column].isna().all()]
    constant = [
        column for column in frame.columns
        if frame[column].nunique(dropna=False) <= 1 and column not in all_missing
    ]
    unnamed = [column for column in columns if column.lower().startswith("unnamed:")]
    empty_rows = int(frame.isna().all(axis=1).sum()) if len(frame) else 0
    issues: list[str] = []
    if duplicates:
        issues.append("Duplicate column names: " + ", ".join(duplicates[:6]))
    if all_missing:
        issues.append("Columns with no values: " + ", ".join(all_missing[:6]))
    if unnamed:
        issues.append("Index-like unnamed columns were detected: " + ", ".join(unnamed[:4]))
    if empty_rows:
        issues.append(f"{empty_rows} row(s) are completely empty.")
    if len(columns) < 2:
        issues.append("The file only has one column of data.")
    return {
        "format": fmt,
        "columns": len(columns),
        "duplicate_columns": duplicates,
        "all_missing_columns": all_missing,
        "constant_columns": constant,
        "unnamed_columns": unnamed,
        "empty_rows": empty_rows,
        "issues": issues,
        "valid": not duplicates and len(columns) >= 2 and len(frame) >= 1,
    }


def _numeric_stats(frame: pd.DataFrame, limit: int = 40) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    numeric = frame.select_dtypes(include=[np.number])
    for column in list(numeric.columns)[:limit]:
        series = numeric[column].replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            continue
        stats[str(column)] = {
            "count": int(series.count()),
            "mean": _json_value(series.mean()),
            "std": _json_value(series.std()),
            "min": _json_value(series.min()),
            "p25": _json_value(series.quantile(0.25)),
            "median": _json_value(series.median()),
            "p75": _json_value(series.quantile(0.75)),
            "max": _json_value(series.max()),
            "zeros": int((series == 0).sum()),
        }
    return stats


def _categorical_profile(frame: pd.DataFrame, limit: int = 40) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for column in list(frame.columns)[:200]:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            continue
        unique = int(series.nunique(dropna=True))
        counts = series.astype("string").fillna("(missing)").value_counts().head(10)
        profile[str(column)] = {
            "unique": unique,
            "missing": int(series.isna().sum()),
            "top": [{"value": str(key), "count": int(value)} for key, value in counts.items()],
        }
        if len(profile) >= limit:
            break
    return profile


def suggest_roles(frame: pd.DataFrame, columns: list[str]) -> dict[str, str | None]:
    """Infer column roles conservatively; never assume an arbitrary column is a label."""

    roles: dict[str, str | None] = {field: None for field in ROLE_FIELDS}
    for field in ("label", "device_id", "timestamp", "source_ip", "destination_ip",
                  "source_port", "destination_port", "protocol"):
        if field == "label":
            candidates = _target_candidates(frame)
            roles[field] = _pick_target(candidates, columns)
            continue
        pattern = ROLE_PATTERNS[field]
        match = next((column for column in columns if pattern.search(column)), None)
        roles[field] = match
    return roles


def _class_distribution(frame: pd.DataFrame, column: str | None, limit: int = 30) -> dict[str, int]:
    if not column or column not in frame.columns:
        return {}
    counts = frame[column].astype("string").fillna("(missing)").value_counts().head(limit)
    return {str(key): int(value) for key, value in counts.items()}


def _target_candidates(frame: pd.DataFrame) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for column in frame.columns:
        series = frame[column]
        unique = series.nunique(dropna=True)
        is_object = series.dtype == object or str(series.dtype).startswith("string")
        hinted = bool(TARGET_HINTS.search(str(column)))
        if not hinted and not (is_object and 2 <= unique <= 40):
            continue
        counts = series.astype("string").fillna("(missing)").value_counts().head(12)
        candidates.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "unique": int(unique),
                "hinted": hinted,
                "top_values": [{"value": str(k), "count": int(v)} for k, v in counts.items()],
            }
        )
    candidates.sort(key=lambda item: (not item["hinted"], item["unique"]))
    return candidates[:14]


def _pick_target(candidates: list[dict[str, Any]], columns: list[str]) -> str | None:
    priority = ["label", "attack_type", "attack_cat", "attack", "class", "type", "target", "category"]
    lowered = {column.lower(): column for column in columns}
    for name in priority:
        if name in lowered:
            return lowered[name]
    for candidate in candidates:
        if candidate["hinted"]:
            return candidate["column"]
    return None


def profile_file(path: Path, fmt: str, sample_limit: int = 50_000) -> dict[str, Any]:
    """Profile a CSV/Parquet file, streaming CSVs so large files stay bounded."""
    sample = _read_head(path, fmt, sample_limit)
    columns = [str(column) for column in sample.columns]
    dtypes = {str(column): str(dtype) for column, dtype in sample.dtypes.items()}
    missing = {str(column): int(value) for column, value in sample.isna().sum().items()}
    duplicates = int(sample.duplicated().sum())
    duplicates_exact = len(sample) < sample_limit
    rows = len(sample)

    if fmt == "csv":
        rows = 0
        missing_total = pd.Series(0, index=sample.columns, dtype="int64")
        seen: set[int] = set()
        over_limit = False
        try:
            for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
                rows += len(chunk)
                missing_total = missing_total.add(chunk.isna().sum(), fill_value=0)
                if not over_limit and rows <= 1_000_000:
                    seen.update(int(value) for value in pd.util.hash_pandas_object(chunk, index=False))
                else:
                    over_limit = True
                    seen = set()
            missing = {str(column): int(value) for column, value in missing_total.items()}
            if not over_limit:
                duplicates = int(rows - len(seen))
                duplicates_exact = True
            else:
                duplicates = int(round(sample.duplicated().mean() * rows))
                duplicates_exact = False
        except pd.errors.ParserError as exc:
            raise DatasetError(f"The CSV file could not be parsed: {exc}") from exc
    else:
        try:
            import pyarrow.parquet as pq

            rows = int(pq.ParquetFile(path).metadata.num_rows)
            if rows > sample_limit:
                missing = {key: int(round(value / max(len(sample), 1) * rows)) for key, value in missing.items()}
        except Exception:  # noqa: BLE001 - metadata is optional
            rows = len(sample)
        duplicates_exact = rows <= sample_limit

    candidates = _target_candidates(sample)
    target = _pick_target(candidates, columns)
    return {
        "rows": int(rows),
        "cols": len(columns),
        "columns": columns,
        "dtypes": dtypes,
        "missing": missing,
        "duplicates": int(max(duplicates, 0)),
        "duplicates_exact": duplicates_exact,
        "target_candidates": candidates,
        "suggested_target": target,
        "class_distribution": _class_distribution(sample, target),
        "profiled_rows": int(len(sample)),
        "profile_sampled": rows > sample_limit,
        "numeric_stats": _numeric_stats(sample),
        "categorical": _categorical_profile(sample),
        "validation": _validate_frame(sample, fmt),
    }


# --------------------------------------------------------------------------- #
# CRUD
# --------------------------------------------------------------------------- #
def _next_version(name: str) -> tuple[int, str | None]:
    existing = db.query_all(
        "SELECT id, version FROM datasets WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)
    )
    if not existing:
        return 1, None
    return int(existing[0]["version"]) + 1, existing[0]["id"]


def import_path(
    source: Path,
    original_filename: str,
    origin: str = "upload",
    notes: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    suffix = Path(original_filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DatasetError(
            "Unsupported file type. Upload CSV, Parquet or JSON/JSONL data."
        )
    if not source.exists() or source.stat().st_size == 0:
        raise DatasetError("The file is empty.")

    dataset_name = name or _safe_stem(original_filename)
    version, parent_id = _next_version(dataset_name)
    dataset_id = db.new_id("ds_")
    stem = _safe_stem(original_filename)
    if suffix in JSON_SUFFIXES:
        # JSON is converted to CSV once at import time; the stored original keeps
        # the pipeline's single, well-tested CSV reader for every format.
        destination = settings.DATASET_DIR / f"{dataset_id}__{stem}.csv"
        fmt = "csv"
        try:
            _json_to_csv(source, destination)
        except DatasetError:
            destination.unlink(missing_ok=True)
            raise
        except OSError as exc:
            destination.unlink(missing_ok=True)
            raise DatasetError(f"Could not convert the JSON upload: {exc}") from exc
        note_suffix = " (converted from JSON)"
    else:
        destination = settings.DATASET_DIR / f"{dataset_id}__{stem}{suffix}"
        shutil.copy2(source, destination)
        fmt = "csv" if suffix == ".csv" else "parquet"
        note_suffix = ""

    try:
        profile = profile_file(destination, fmt)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if profile["rows"] == 0:
        destination.unlink(missing_ok=True)
        raise DatasetError("The uploaded file contains a header but no data rows.")
    validation = profile["validation"]
    if not validation["valid"]:
        destination.unlink(missing_ok=True)
        details = "; ".join(validation["issues"]) or "the schema could not be validated"
        raise DatasetError(f"Dataset validation failed: {details}")

    roles = suggest_roles(
        _read_head(destination, fmt, min(2000, max(profile["profiled_rows"], 1))),
        profile["columns"],
    )
    roles["label"] = profile["suggested_target"]
    record = {
        "id": dataset_id,
        "name": dataset_name,
        "version": version,
        "parent_id": parent_id,
        "origin": origin,
        "filename": original_filename,
        "stored_path": str(destination),
        "format": fmt,
        "size_bytes": int(destination.stat().st_size),
        "rows": profile["rows"],
        "cols": profile["cols"],
        "target_column": profile["suggested_target"],
        "columns_json": db.as_json(profile["columns"]),
        "dtypes_json": db.as_json(profile["dtypes"]),
        "missing_json": db.as_json(profile["missing"]),
        "duplicates": profile["duplicates"],
        "class_distribution_json": db.as_json(profile["class_distribution"]),
        "target_candidates_json": db.as_json(profile["target_candidates"]),
        "roles_json": db.as_json(roles),
        "numeric_stats_json": db.as_json(profile["numeric_stats"]),
        "categorical_json": db.as_json(profile["categorical"]),
        "validation_json": db.as_json(validation),
        "status": "ready",
        "notes": f"{notes}{note_suffix}" if notes else (note_suffix.strip() or None),
        "created_at": db.utc_now(),
    }
    db.insert("datasets", record)
    return dataset_record(record)


def dataset_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "version": row["version"],
        "parent_id": row.get("parent_id"),
        "origin": row["origin"],
        "filename": row["filename"],
        "format": row["format"],
        "size_bytes": row["size_bytes"],
        "rows": row["rows"],
        "cols": row["cols"],
        "target_column": row.get("target_column"),
        "columns": db.parse_json(row.get("columns_json"), []),
        "dtypes": db.parse_json(row.get("dtypes_json"), {}),
        "missing": db.parse_json(row.get("missing_json"), {}),
        "duplicates": row.get("duplicates", 0),
        "class_distribution": db.parse_json(row.get("class_distribution_json"), {}),
        "target_candidates": db.parse_json(row.get("target_candidates_json"), []),
        "roles": db.parse_json(row.get("roles_json"), {}),
        "numeric_stats": db.parse_json(row.get("numeric_stats_json"), {}),
        "categorical": db.parse_json(row.get("categorical_json"), {}),
        "validation": db.parse_json(row.get("validation_json"), {}),
        "status": row["status"],
        "notes": row.get("notes"),
        "created_at": row["created_at"],
    }


def list_datasets() -> list[dict[str, Any]]:
    rows = db.query_all("SELECT * FROM datasets ORDER BY created_at DESC")
    return [dataset_record(row) for row in rows]


def get_dataset(dataset_id: str) -> dict[str, Any]:
    row = db.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    if not row:
        raise DatasetError("Dataset not found.")
    return dataset_record(row)


def get_dataset_row(dataset_id: str) -> dict[str, Any]:
    row = db.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    if not row:
        raise DatasetError("Dataset not found.")
    return row


def set_target(dataset_id: str, target_column: str) -> dict[str, Any]:
    return set_roles(dataset_id, {"label": target_column})


def set_roles(dataset_id: str, roles: dict[str, Any]) -> dict[str, Any]:
    """Assign semantic column roles, validating every column exists.

    The label role is only ever applied when the caller names a real column, so
    an arbitrary feature is never silently treated as ground truth. Passing
    ``None`` (or ``""``) clears the label and marks the dataset unlabelled.
    """

    row = get_dataset_row(dataset_id)
    columns = db.parse_json(row["columns_json"], [])
    lowered = {str(column).lower(): str(column) for column in columns}
    current = db.parse_json(row.get("roles_json"), {})
    updated: dict[str, Any] = {field: current.get(field) for field in ROLE_FIELDS}
    for field, value in (roles or {}).items():
        if field not in ROLE_FIELDS:
            raise DatasetError(f"Unknown column role '{field}'.")
        if value in (None, ""):
            updated[field] = None
            continue
        resolved = lowered.get(str(value).lower())
        if resolved is None:
            raise DatasetError(f"Column '{value}' does not exist in this dataset.")
        updated[field] = resolved

    if updated.get("source_ip") and updated.get("device_id") == updated.get("source_ip"):
        raise DatasetError("The device ID and source IP roles must be different columns.")

    target = updated.get("label")
    distribution_config = current.get("label_distribution") or {}
    if target:
        frame = _read_head(Path(row["stored_path"]), row["format"], 100_000)
        distribution = _class_distribution(frame, target)
        distribution_config = distribution
        db.execute(
            "UPDATE datasets SET target_column = ?, class_distribution_json = ?, roles_json = ?"
            " WHERE id = ?",
            (target, db.as_json(distribution), db.as_json(updated), dataset_id),
        )
    else:
        db.execute(
            "UPDATE datasets SET target_column = NULL, class_distribution_json = '{}',"
            " roles_json = ? WHERE id = ?",
            (db.as_json(updated), dataset_id),
        )
    return get_dataset(dataset_id)


def preview(dataset_id: str, limit: int = 50) -> dict[str, Any]:
    row = get_dataset_row(dataset_id)
    frame = _read_head(Path(row["stored_path"]), row["format"], max(1, min(limit, 200)))
    profile = []
    for column in frame.columns:
        series = frame[column]
        profile.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "sample": [_json_value(value) for value in series.dropna().head(3).tolist()],
            }
        )
    return {
        "dataset_id": dataset_id,
        "rows": frame.shape[0],
        "columns": [str(column) for column in frame.columns],
        "records": _serialize_frame(frame),
        "profile": profile,
    }


def delete_dataset(dataset_id: str) -> None:
    row = get_dataset_row(dataset_id)
    runs = db.query_all("SELECT * FROM preprocess_runs WHERE dataset_id = ?", (dataset_id,))
    for run in runs:
        shutil.rmtree(Path(run["artifact_path"]).parent, ignore_errors=True)
        experiments = db.query_all("SELECT * FROM experiments WHERE preprocess_id = ?", (run["id"],))
        for experiment in experiments:
            for key in ("artifact_path", "preprocessor_path", "predictions_path"):
                if experiment.get(key):
                    Path(experiment[key]).unlink(missing_ok=True)
        db.execute("DELETE FROM experiments WHERE preprocess_id = ?", (run["id"],))
    db.execute("DELETE FROM preprocess_runs WHERE dataset_id = ?", (dataset_id,))
    Path(row["stored_path"]).unlink(missing_ok=True)
    db.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))


def read_frame(dataset_id: str) -> pd.DataFrame:
    row = get_dataset_row(dataset_id)
    path = Path(row["stored_path"])
    if row["format"] == "parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------- #
# Kaggle
# --------------------------------------------------------------------------- #
def kaggle_status() -> dict[str, Any]:
    """Credential status without ever returning token material."""
    return kaggle.credential_status()


def kaggle_verify() -> dict[str, Any]:
    """Actively check the configured Kaggle credentials against the API."""
    return kaggle.verify_credentials()


def kaggle_presets() -> list[dict[str, str]]:
    return KAGGLE_PRESETS


def import_kaggle(slug: str, job: Job) -> list[dict[str, Any]]:
    """Download, extract and persist an arbitrary Kaggle dataset."""

    reference = kaggle.validate_slug(slug)

    def progress(value: float, message: str) -> None:
        job.update(0.02 + 0.58 * max(0.0, min(1.0, value)), message)

    files = kaggle.download_and_extract(reference, progress)
    job.update(0.62, f"Validating {len(files)} extracted file(s)")
    supported = [path for path in files if path.suffix.lower() in SUPPORTED_SUFFIXES]
    if not supported:
        raise DatasetError("No CSV or Parquet files were found in the Kaggle archive.")
    cap = 20
    imported: list[dict[str, Any]] = []
    skipped: list[str] = []
    for index, path in enumerate(supported):
        if index >= cap:
            skipped.append(path.name)
            continue
        job.update(
            0.65 + 0.33 * index / max(len(supported[:cap]), 1),
            f"Validating and profiling {path.name} ({index + 1}/{len(supported[:cap])})",
        )
        try:
            imported.append(
                import_path(
                    path,
                    path.name,
                    origin="kaggle",
                    notes=f"Imported from Kaggle dataset {reference}",
                    name=f"{reference.split('/')[-1]}__{_safe_stem(path.name)}",
                )
            )
        except DatasetError as exc:
            skipped.append(f"{path.name} ({exc})")
    if not imported:
        raise DatasetError(
            "Kaggle files were downloaded but none could be imported: " + "; ".join(skipped[:4])
        )
    note = f"Imported {len(imported)} file(s) from {reference}."
    if skipped:
        note += f" Skipped: {'; '.join(skipped[:4])}."
    job.update(0.99, note)
    return imported


def export_dataset_csv(dataset_id: str) -> pd.DataFrame:
    return read_frame(dataset_id)
