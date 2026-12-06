"""Unit tests for HeartDiseasePredictor bundle verification, loading, and inference."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from heart_disease_tabular.config import load_config, sha256_file
from heart_disease_tabular.pipeline import build_candidate_pipelines
from heart_disease_tabular.predictor import (
    BundleVerificationError,
    HeartDiseasePredictor,
    ModelLoadError,
)
from heart_disease_tabular.schemas import PredictionRequest

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "configs" / "experiment.toml"


def _write_fixture_bundle(bundle_dir: Path, *, threshold: float | None = 0.55) -> Path:
    cfg = load_config(CONFIG_PATH).data
    rng = np.random.default_rng(123)
    n = 36
    X = pd.DataFrame(
        {
            "age": rng.integers(38, 74, size=n).astype(float),
            "trestbps": rng.integers(110, 165, size=n).astype(float),
            "chol": rng.integers(180, 320, size=n).astype(float),
            "sex": rng.choice([0.0, 1.0], size=n),
            "cp": rng.choice([1.0, 2.0, 3.0, 4.0], size=n),
            "fbs": rng.choice([0.0, 1.0], size=n),
            "restecg": rng.choice([0.0, 1.0, 2.0], size=n),
        }
    )
    y = ((X["age"] > 55).astype(int) | (X["cp"] == 4.0).astype(int)).to_numpy(dtype=int)

    pipe = build_candidate_pipelines(cfg, seed=42)["logistic_regression"]
    pipe.fit(X, y)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    model_path = bundle_dir / "model.joblib"
    joblib.dump(pipe, model_path)

    manifest = {
        "model_version": "0.1.0-test",
        "selected_model": "logistic_regression",
        "score_variant": "raw",
        "feature_columns": list(cfg.feature_columns),
        "threshold": threshold,
        "model_filename": "model.joblib",
        "artifact_hashes": {"model.joblib": sha256_file(model_path)},
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  manifest.json\n", encoding="utf-8"
    )
    return bundle_dir


def test_predictor_loads_verified_bundle_and_predicts_with_null_imputation(tmp_path: Path) -> None:
    bundle_dir = _write_fixture_bundle(tmp_path / "bundle", threshold=0.55)
    predictor = HeartDiseasePredictor.from_bundle(bundle_dir)

    assert predictor.model_version == "0.1.0-test"
    req = PredictionRequest(
        age=58, sex=1, cp=4, trestbps=None, chol=248, fbs=0, restecg=None
    )
    resp = predictor.predict(req)
    assert resp.model_version == "0.1.0-test"
    assert 0.0 <= resp.score <= 1.0
    assert resp.threshold == 0.55
    assert resp.decision == (resp.score >= 0.55)
    assert resp.research_demo is True


def test_predictor_score_only_mode_when_threshold_is_none(tmp_path: Path) -> None:
    bundle_dir = _write_fixture_bundle(tmp_path / "bundle_score_only", threshold=None)
    predictor = HeartDiseasePredictor.from_bundle(bundle_dir)
    req = PredictionRequest(
        age=52, sex=0, cp=2, trestbps=128, chol=210, fbs=0, restecg=0
    )
    resp = predictor.predict(req)
    assert resp.threshold is None
    assert resp.decision is None
    assert 0.0 <= resp.score <= 1.0


def test_predictor_rejects_tampered_model_artifact(tmp_path: Path) -> None:
    bundle_dir = _write_fixture_bundle(tmp_path / "tampered")
    # Corrupt one byte of model.joblib
    model_path = bundle_dir / "model.joblib"
    model_path.write_bytes(model_path.read_bytes() + b"corrupt")

    with pytest.raises(BundleVerificationError, match="SHA-256 mismatch"):
        HeartDiseasePredictor.from_bundle(bundle_dir)


def test_predictor_fails_cleanly_on_missing_bundle(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="Model manifest not found"):
        HeartDiseasePredictor.from_bundle(tmp_path / "does_not_exist")
