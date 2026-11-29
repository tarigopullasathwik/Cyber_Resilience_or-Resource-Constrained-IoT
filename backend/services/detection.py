"""Incremental detection engine for live telemetry.

This is the streaming counterpart of the research detector. It keeps the same
principles, adapted to arbitrary feature schemas:

* a **per-device** behavioural profile built from median and MAD, so a busy
  gateway and a sleepy sensor are not compared against each other;
* an **Isolation Forest** fitted on that device's own recent behaviour;
* a **fused score** that blends the robust statistical deviation with the
  Isolation Forest score (and, when a trained experiment is attached, the
  supervised model probability);
* an **adaptive threshold** that only learns from scores below the current
  threshold, so an attacker cannot drag it upwards by flooding anomalies
  (anti-poisoning);
* explicit warm-up: before a device has enough observations it is reported as
  ``warming_up`` and never flagged, instead of guessing.

Everything is computed from received telemetry only. No synthetic events are
produced, and no labels are used.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .. import settings

EPS = 1e-9
STAT_WEIGHT = 0.6
IF_WEIGHT = 0.4


@dataclass
class DeviceState:
    device_id: str
    samples: deque[np.ndarray]
    scores: deque[float]
    threshold: float | None = None
    learned_threshold: float | None = None
    observations: int = 0
    flags: int = 0
    isolation: Any = None
    isolation_centre: float = 0.0
    isolation_scale: float = 1.0
    isolation_seen: int = 0
    last_score: float | None = None
    last_seen: str | None = None
    feature_names: tuple[str, ...] = field(default_factory=tuple)

    def median_mad(self) -> tuple[np.ndarray, np.ndarray]:
        values = np.vstack(self.samples)
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0)
        return median, np.maximum(1.4826 * mad, 1e-6)


def _severity(score: float, threshold: float, anomalous: bool, criticality: str) -> str:
    if not anomalous or threshold <= 0:
        return "none"
    ratio = score / max(threshold, EPS)
    if ratio < 1.15:
        level = 1
    elif ratio < 1.5:
        level = 2
    elif ratio < 2.0:
        level = 3
    else:
        level = 4
    if str(criticality).lower() == "critical" and level < 4:
        level += 1
    return {1: "low", 2: "medium", 3: "high", 4: "critical"}[level]


class StreamingDetector:
    def __init__(
        self,
        window: int | None = None,
        warmup: int | None = None,
        seed: int = 42,
    ) -> None:
        self.window = int(window or settings.DETECTION_WINDOW)
        self.warmup = int(warmup or settings.DETECTION_WARMUP_SAMPLES)
        self.seed = seed
        self._states: dict[str, DeviceState] = {}
        self._lock = threading.RLock()
        self._experiment_id: str | None = None
        self._model: Any = None
        self._pipeline: Any = None
        self._feature_columns: list[str] = []
        self._model_threshold = 0.5
        self._model_kind = "probability"
        self._model_error: str | None = None
        self._model_scorer: Callable[[dict[str, float]], float | None] | None = None
        self.feature_names: tuple[str, ...] = ()

    # ------------------------------------------------------------------ config
    def attach_experiment(self, experiment_id: str | None) -> dict[str, Any]:
        """Optionally fuse a saved experiment's model into live scoring."""

        with self._lock:
            self._experiment_id = experiment_id or None
            self._model = self._pipeline = None
            self._model_scorer = None
            self._model_error = None
            if not experiment_id:
                return self.describe()
            try:
                import joblib

                from . import modeling

                artifact = modeling.load_artifact(experiment_id)
                pipeline_bundle = joblib.load(artifact["preprocessor_path"])
                self._model = artifact["model"]
                self._pipeline = pipeline_bundle["pipeline"]
                self._feature_columns = list(pipeline_bundle["feature_columns"])
                self._model_threshold = float(artifact.get("threshold", 0.5))
                self._model_kind = artifact.get("score_kind", "probability")
                self._model_norm = (
                    float(artifact.get("norm_low", 0.0)),
                    float(artifact.get("norm_high", 1.0)),
                )
            except Exception as exc:  # noqa: BLE001 - live detection must still work
                self._model_error = f"Could not attach experiment: {exc}"
            return self.describe()

    def describe(self) -> dict[str, Any]:
        with self._lock:
            return {
                "experiment_id": self._experiment_id,
                "model_attached": self._model is not None,
                "model_error": self._model_error,
                "feature_names": list(self.feature_names),
                "window": self.window,
                "warmup_samples": self.warmup,
                "devices": len(self._states),
                "fusion": {
                    "statistical_weight": STAT_WEIGHT if self._model is None else 0.3,
                    "isolation_forest_weight": IF_WEIGHT if self._model is None else 0.2,
                    "model_weight": 0.0 if self._model is None else 0.5,
                    "method": "median/MAD robust deviation + Isolation Forest"
                    + (" + saved model" if self._model is not None else ""),
                },
            }

    # ------------------------------------------------------------------ scoring
    def _model_score(self, features: dict[str, float]) -> float | None:
        if self._model is None or self._pipeline is None:
            return None
        try:
            import pandas as pd

            from .modeling import _raw_scores, normalize_scores

            missing = [name for name in self._feature_columns if name not in features]
            if missing:
                return None
            row = pd.DataFrame([{name: features[name] for name in self._feature_columns}])
            matrix = self._pipeline.transform(row)
            if hasattr(matrix, "toarray"):
                matrix = matrix.toarray()
            raw = _raw_scores(self._model, np.asarray(matrix, dtype=np.float32))
            if self._model_kind == "probability":
                return float(np.clip(raw[0], 0.0, 1.0))
            return float(normalize_scores(raw, *self._model_norm)[0])
        except Exception:  # noqa: BLE001 - fall back to the unsupervised fused score
            return None

    def _vector(self, features: dict[str, float]) -> np.ndarray | None:
        if not self.feature_names:
            names = tuple(sorted(
                name for name, value in features.items()
                if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value))
            ))
            if not names:
                return None
            self.feature_names = names
        vector = []
        for name in self.feature_names:
            value = features.get(name)
            try:
                number = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                number = float("nan")
            vector.append(number if np.isfinite(number) else float("nan"))
        return np.asarray(vector, dtype=float)

    def observe(
        self,
        device_id: str,
        features: dict[str, float],
        criticality: str = "medium",
    ) -> dict[str, Any]:
        with self._lock:
            vector = self._vector(features)
            if vector is None:
                return {
                    "device_id": device_id,
                    "status": "no_numeric_features",
                    "score": None,
                    "threshold": None,
                    "is_anomalous": False,
                    "severity": "none",
                    "reason": "No finite numeric features were present in this message.",
                }
            state = self._states.get(device_id)
            if state is None:
                state = DeviceState(
                    device_id=device_id,
                    samples=deque(maxlen=self.window),
                    scores=deque(maxlen=self.window),
                    feature_names=self.feature_names,
                )
                self._states[device_id] = state
            if state.feature_names != self.feature_names:
                vector = np.resize(vector, len(self.feature_names))
                state.feature_names = self.feature_names

            missing = int(np.isnan(vector).sum())
            filled = vector.copy()
            if len(state.samples) >= 5:
                median, _ = state.median_mad()
                filled = np.where(np.isnan(filled), median, filled)
            filled = np.nan_to_num(filled, nan=0.0, posinf=0.0, neginf=0.0)

            stat_score = 0.0
            contributions: dict[str, float] = {}
            if len(state.samples) >= 3:
                median, mad = state.median_mad()
                z = np.abs(filled - median) / mad
                z = np.nan_to_num(z, nan=0.0, posinf=0.0)
                order = np.argsort(z)[::-1][:4]
                aggregate = float(z[order].mean()) if len(order) else 0.0
                stat_score = aggregate / (aggregate + 3.0)
                contributions = {
                    self.feature_names[index]: round(float(z[index]), 4)
                    for index in order if float(z[index]) > 0
                }

            if_score: float | None = None
            if len(state.samples) >= self.warmup:
                if state.isolation is None or state.isolation_seen % 50 == 0:
                    self._fit_isolation(state)
                if state.isolation is not None:
                    decision = float(state.isolation.decision_function(filled.reshape(1, -1))[0])
                    z_if = (state.isolation_centre - decision) / max(state.isolation_scale, EPS)
                    if_score = float(abs(z_if) / (abs(z_if) + 3.0))

            model_score = self._model_score(features)

            weights = {"stat": STAT_WEIGHT, "if": IF_WEIGHT, "model": 0.0}
            if self._model is not None and model_score is not None:
                weights = {"stat": 0.3, "if": 0.2, "model": 0.5}
            total = weights["stat"] + (weights["if"] if if_score is not None else 0.0) + (
                weights["model"] if model_score is not None else 0.0
            )
            fused = (
                weights["stat"] * stat_score
                + (weights["if"] * if_score if if_score is not None else 0.0)
                + (weights["model"] * model_score if model_score is not None else 0.0)
            ) / max(total, EPS)
            fused = float(np.clip(fused, 0.0, 1.0))

            state.samples.append(filled)
            state.observations += 1
            state.last_score = round(fused, 6)

            warming = state.observations < self.warmup
            if not warming:
                state.scores.append(fused)
                if state.threshold is None:
                    reference = np.asarray(state.scores, dtype=float)
                    median = float(np.median(reference))
                    mad = float(np.median(np.abs(reference - median))) * 1.4826
                    threshold = max(float(np.quantile(reference, 0.95)), median + 3.0 * mad, 0.25)
                    state.threshold = float(np.clip(threshold, 0.2, 0.95))
                    state.learned_threshold = state.threshold
                elif fused < state.threshold:
                    # Anti-poisoning: only benign-looking scores may move the threshold.
                    state.threshold = float(np.clip(
                        0.98 * state.threshold + 0.02 * fused, 0.2, 0.95
                    ))

            threshold = state.threshold if state.threshold is not None else 1.0
            anomalous = bool(state.threshold is not None and fused >= threshold)
            if anomalous:
                state.flags += 1

            result = {
                "device_id": device_id,
                "status": "warming_up" if warming else "scored",
                "score": round(fused, 6),
                "stat_score": round(stat_score, 6),
                "if_score": None if if_score is None else round(if_score, 6),
                "model_score": None if model_score is None else round(model_score, 6),
                "threshold": round(threshold, 6),
                "is_anomalous": anomalous,
                "severity": "none" if warming else _severity(fused, threshold, anomalous, criticality),
                "contributions": contributions,
                "observations": state.observations,
                "warming_up": warming,
                "warmup_remaining": max(0, self.warmup - state.observations),
                "missing_features": missing,
            }
            if warming:
                result["reason"] = (
                    f"Profiling this device ({state.observations}/{self.warmup} observations). "
                    "No alert is raised during warm-up."
                )
            return result

    def _fit_isolation(self, state: DeviceState) -> None:
        try:
            from sklearn.ensemble import IsolationForest

            matrix = np.vstack(state.samples)
            model = IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=self.seed,
                n_jobs=1,
            )
            model.fit(matrix)
            decisions = model.decision_function(matrix)
            centre = float(np.median(decisions))
            scale = float(np.median(np.abs(decisions - centre))) * 1.4826
            state.isolation = model
            state.isolation_centre = centre
            state.isolation_scale = max(scale, 1e-3)
        except Exception:  # noqa: BLE001 - statistical scoring still works
            state.isolation = None
        state.isolation_seen = state.observations

    # ------------------------------------------------------------------ read
    def snapshot(self, device_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._states.get(device_id)
            if state is None:
                return None
            return {
                "device_id": device_id,
                "observations": state.observations,
                "flags": state.flags,
                "threshold": None if state.threshold is None else round(state.threshold, 6),
                "calibrated_threshold": None if state.learned_threshold is None
                else round(state.learned_threshold, 6),
                "last_score": state.last_score,
                "warming_up": state.observations < self.warmup,
                "samples": len(state.samples),
            }

    def reset(self) -> None:
        with self._lock:
            self._states.clear()


detector = StreamingDetector()
