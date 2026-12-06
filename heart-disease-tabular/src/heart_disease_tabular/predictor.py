"""Typed predictor interface and verified bundle loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd

from heart_disease_tabular.config import sha256_file
from heart_disease_tabular.schemas import PredictionRequest, PredictionResponse


class ModelLoadError(RuntimeError):
    """Raised when a model bundle is missing or structurally invalid."""


class BundleVerificationError(ModelLoadError):
    """Raised when a model bundle fails SHA-256 integrity verification."""


class PredictorProtocol(Protocol):
    """Minimal serving interface so FastAPI routes can accept injected fake predictors."""

    @property
    def model_version(self) -> str: ...

    def predict(self, request: PredictionRequest) -> PredictionResponse: ...


def verify_bundle_integrity(
    bundle_dir: Path,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify manifest and model artifact SHA-256 digests before deserializing joblib."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ModelLoadError(f"Model manifest not found at {manifest_path}")

    actual_manifest_sha = sha256_file(manifest_path)

    # Check either explicit expected digest or trusted sidecar digest file if present.
    trusted_digest_file = bundle_dir / "manifest.sha256"
    expected_sha = expected_manifest_sha256
    if expected_sha is None and trusted_digest_file.is_file():
        expected_sha = trusted_digest_file.read_text(encoding="utf-8").strip().split()[0]

    if expected_sha is not None and actual_manifest_sha != expected_sha:
        raise BundleVerificationError(
            "Manifest SHA-256 mismatch: bundle integrity verification failed."
        )

    try:
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelLoadError(f"Malformed manifest.json: {exc}") from exc

    required_keys = {"model_version", "feature_columns", "artifact_hashes", "selected_model"}
    missing = required_keys - set(manifest.keys())
    if missing:
        raise ModelLoadError(f"Manifest missing required keys: {sorted(missing)}")

    model_rel = manifest.get("model_filename", "model.joblib")
    model_path = bundle_dir / model_rel
    if not model_path.is_file():
        raise ModelLoadError(f"Model artifact not found at {model_path}")

    expected_model_sha = manifest["artifact_hashes"].get(model_rel)
    if not expected_model_sha:
        raise BundleVerificationError(f"Manifest does not record a trusted SHA-256 for {model_rel}")

    actual_model_sha = sha256_file(model_path)
    if actual_model_sha != expected_model_sha:
        raise BundleVerificationError(
            f"Model artifact '{model_rel}' SHA-256 mismatch: refusing to deserialize."
        )

    return manifest


class HeartDiseasePredictor:
    """Typed predictor owning a verified scikit-learn model and its version metadata."""

    def __init__(
        self,
        *,
        estimator: Any,
        model_version: str,
        feature_columns: tuple[str, ...],
        threshold: float | None,
        score_variant: str = "raw",
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self._estimator = estimator
        self._model_version = model_version
        self._feature_columns = feature_columns
        self._threshold = threshold
        self._score_variant = score_variant
        self._manifest = manifest or {}

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def threshold(self) -> float | None:
        return self._threshold

    @property
    def score_variant(self) -> str:
        return self._score_variant

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self._feature_columns

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path,
        expected_manifest_sha256: str | None = None,
    ) -> HeartDiseasePredictor:
        """Verify digests and load a versioned model bundle from disk."""
        manifest = verify_bundle_integrity(
            bundle_dir=bundle_dir,
            expected_manifest_sha256=expected_manifest_sha256,
        )
        model_rel = manifest.get("model_filename", "model.joblib")
        model_path = bundle_dir / model_rel
        try:
            estimator = joblib.load(model_path)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model artifact: {exc}") from exc

        if not hasattr(estimator, "predict_proba"):
            raise ModelLoadError("Loaded estimator does not expose predict_proba().")

        threshold_val = manifest.get("threshold")
        threshold = float(threshold_val) if threshold_val is not None else None

        return cls(
            estimator=estimator,
            model_version=str(manifest["model_version"]),
            feature_columns=tuple(manifest["feature_columns"]),
            threshold=threshold,
            score_variant=str(manifest.get("score_variant", "raw")),
            manifest=manifest,
        )

    def predict_proba_frame(self, frame: pd.DataFrame) -> np.ndarray:
        """Score a validated DataFrame containing the ordered predictor columns."""
        ordered = frame[list(self._feature_columns)]
        probs = self._estimator.predict_proba(ordered)[:, 1]
        return np.asarray(probs, dtype=float)

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        """Score a single validated PredictionRequest and apply the frozen threshold if set."""
        row = request.to_feature_dict()
        frame = pd.DataFrame([row], columns=list(self._feature_columns))
        score = float(self.predict_proba_frame(frame)[0])
        if not np.isfinite(score):
            raise RuntimeError("Model produced a non-finite score.")
        score = float(np.clip(score, 0.0, 1.0))

        if self._threshold is None:
            decision: bool | None = None
            threshold_out: float | None = None
        else:
            decision = bool(score >= self._threshold)
            threshold_out = round(self._threshold, 6)

        return PredictionResponse(
            model_version=self._model_version,
            score=round(score, 6),
            decision=decision,
            threshold=threshold_out,
            research_demo=True,
        )
