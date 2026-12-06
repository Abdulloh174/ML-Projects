"""FastAPI contract tests using injected fake predictors and a real fixture bundle."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from heart_disease_tabular.api import create_app
from heart_disease_tabular.config import load_config, sha256_file
from heart_disease_tabular.pipeline import build_candidate_pipelines
from heart_disease_tabular.predictor import HeartDiseasePredictor, ModelLoadError
from heart_disease_tabular.schemas import PredictionRequest, PredictionResponse

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "configs" / "experiment.toml"

VALID_PAYLOAD = {
    "age": 58,
    "sex": 1,
    "cp": 4,
    "trestbps": 142,
    "chol": 248,
    "fbs": 0,
    "restecg": 2,
}


class DeterministicFakePredictor:
    def __init__(self, *, score: float = 0.72, threshold: float | None = 0.65) -> None:
        self._score = score
        self._threshold = threshold

    @property
    def model_version(self) -> str:
        return "fake-1.0.0"

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        decision = None if self._threshold is None else (self._score >= self._threshold)
        return PredictionResponse(
            model_version=self.model_version,
            score=self._score,
            decision=decision,
            threshold=self._threshold,
            research_demo=True,
        )


class FailingPredictor:
    @property
    def model_version(self) -> str:
        return "broken-1.0.0"

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        raise RuntimeError("Simulated inference backend failure")


def test_health_and_valid_predict_with_fake_predictor() -> None:
    app = create_app(predictor=DeterministicFakePredictor(score=0.72, threshold=0.65))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ready",
            "model_version": "fake-1.0.0",
            "research_demo": True,
        }

        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        assert resp.json() == {
            "model_version": "fake-1.0.0",
            "score": 0.72,
            "decision": True,
            "threshold": 0.65,
            "research_demo": True,
        }


def test_predict_rejects_unknown_category_without_echoing_raw_input() -> None:
    app = create_app(predictor=DeterministicFakePredictor())
    bad = dict(VALID_PAYLOAD)
    bad["cp"] = 999
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "validation_error"
        assert "cp" in body["fields"]
        # Raw value must NOT be echoed back in error response
        assert "999" not in resp.text


def test_predict_rejects_missing_key_extra_field_bool_and_malformed_json() -> None:
    app = create_app(predictor=DeterministicFakePredictor())
    with TestClient(app) as client:
        # Missing required key
        missing = {k: v for k, v in VALID_PAYLOAD.items() if k != "age"}
        r_missing = client.post("/predict", json=missing)
        assert r_missing.status_code == 422
        assert "age" in r_missing.json()["fields"]

        # Extra unexpected key (such as leaked target `num`)
        extra = {**VALID_PAYLOAD, "num": 1}
        r_extra = client.post("/predict", json=extra)
        assert r_extra.status_code == 422

        # Boolean masquerading as int
        bool_payload = {**VALID_PAYLOAD, "sex": True}
        r_bool = client.post("/predict", json=bool_payload)
        assert r_bool.status_code == 422

        # Malformed JSON
        r_malformed = client.post(
            "/predict",
            content="{not-valid-json",
            headers={"content-type": "application/json"},
        )
        assert r_malformed.status_code == 422
        assert r_malformed.json()["error"] == "malformed_json"


def test_oversized_body_rejected_before_parsing() -> None:
    app = create_app(predictor=DeterministicFakePredictor(), max_body_bytes=128)
    huge = json.dumps({**VALID_PAYLOAD, "pad": "x" * 512})
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            content=huge,
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 413
        assert resp.json()["error"] == "payload_too_large"


def test_failing_predictor_returns_consistent_500() -> None:
    app = create_app(predictor=FailingPredictor())
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "internal_error"
        assert "Simulated" not in resp.text


def test_startup_fails_when_bundle_missing(tmp_path: Path) -> None:
    app = create_app(bundle_dir=tmp_path / "missing_bundle")
    with pytest.raises(ModelLoadError), TestClient(app):
        pass


def test_offline_predictor_and_api_response_agree_exactly(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH).data
    rng = np.random.default_rng(42)
    n = 30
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
    y = ((X["age"] > 54).astype(int) | (X["cp"] == 4.0).astype(int)).to_numpy(dtype=int)
    pipe = build_candidate_pipelines(cfg, seed=42)["logistic_regression"]
    pipe.fit(X, y)

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model_path = bundle_dir / "model.joblib"
    joblib.dump(pipe, model_path)
    manifest = {
        "model_version": "0.1.0-agree",
        "selected_model": "logistic_regression",
        "score_variant": "raw",
        "feature_columns": list(cfg.feature_columns),
        "threshold": 0.60,
        "model_filename": "model.joblib",
        "artifact_hashes": {"model.joblib": sha256_file(model_path)},
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  manifest.json\n", encoding="utf-8"
    )

    offline = HeartDiseasePredictor.from_bundle(bundle_dir)
    offline_resp = offline.predict(PredictionRequest(**VALID_PAYLOAD))

    app = create_app(bundle_dir=bundle_dir)
    with TestClient(app) as client:
        api_resp = client.post("/predict", json=VALID_PAYLOAD)
        assert api_resp.status_code == 200
        assert api_resp.json() == offline_resp.model_dump()
