"""Unit tests for leak-safe preprocessing, imputation, unseen categories, and thresholds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from heart_disease_tabular.config import load_config
from heart_disease_tabular.pipeline import (
    FoldQuantileClipper,
    build_candidate_pipelines,
    build_preprocessor,
    compute_binary_metrics,
    select_threshold_with_precision_floor,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "configs" / "experiment.toml"


def _make_training_fixture(n: int = 40) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "age": rng.integers(35, 72, size=n).astype(float),
            "trestbps": rng.integers(110, 165, size=n).astype(float),
            "chol": rng.integers(175, 310, size=n).astype(float),
            "sex": rng.choice([0.0, 1.0], size=n),
            "cp": rng.choice([1.0, 2.0, 3.0, 4.0], size=n),
            "fbs": rng.choice([0.0, 1.0], size=n),
            "restecg": rng.choice([0.0, 1.0, 2.0], size=n),
        }
    )
    y = ((df["age"] > 54).astype(int) ^ (df["cp"] == 4.0).astype(int)).to_numpy(dtype=int)
    return df, y


def test_train_only_scaling_and_imputation_unaffected_by_holdout_extremes() -> None:
    cfg = load_config(CONFIG_PATH).data
    X_train, _ = _make_training_fixture(30)
    X_holdout = X_train.iloc[:5].copy()
    X_holdout.loc[0, "chol"] = 9999.0  # Extreme outlier strictly in holdout
    X_holdout.loc[1, "trestbps"] = 5000.0

    prep_a = build_preprocessor(cfg, scale_numeric=True)
    prep_a.fit(X_train)
    mean_before = prep_a.named_transformers_["numeric"].named_steps["scaler"].mean_.copy()
    scale_before = prep_a.named_transformers_["numeric"].named_steps["scaler"].scale_.copy()

    # Transforming extreme holdout rows must never alter fitted training parameters
    transformed = prep_a.transform(X_holdout)
    assert transformed.shape[0] == len(X_holdout)
    assert np.allclose(
        prep_a.named_transformers_["numeric"].named_steps["scaler"].mean_, mean_before
    )
    assert np.allclose(
        prep_a.named_transformers_["numeric"].named_steps["scaler"].scale_, scale_before
    )


def test_injected_missing_values_and_unseen_categories_are_handled_safely() -> None:
    cfg = load_config(CONFIG_PATH).data
    X_train, y_train = _make_training_fixture(40)
    # Remove restecg == 2.0 from training so it acts as an unseen category at transform time
    X_train["restecg"] = X_train["restecg"].replace(2.0, 0.0)

    X_test = X_train.iloc[:4].copy().reset_index(drop=True)
    X_test.loc[0, "age"] = np.nan
    X_test.loc[0, "chol"] = np.nan
    X_test.loc[1, "cp"] = np.nan
    X_test.loc[2, "restecg"] = 2.0  # Unseen category at inference time

    pipelines = build_candidate_pipelines(cfg, seed=42)
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        assert probs.shape == (4,), f"Unexpected output shape for {name}"
        assert np.isfinite(probs).all(), f"Non-finite probabilities for {name}"
        assert ((probs >= 0.0) & (probs <= 1.0)).all()


def test_fold_quantile_clipper_uses_training_bounds_only() -> None:
    X_tr = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
    X_val = np.array([[-100.0], [25.0], [500.0]])
    clipper = FoldQuantileClipper(lower_quantile=0.1, upper_quantile=0.9)
    clipper.fit(X_tr)
    clipped = clipper.transform(X_val)
    assert clipped[0, 0] == clipper.lower_bounds_[0]
    assert clipped[1, 0] == 25.0
    assert clipped[2, 0] == clipper.upper_bounds_[0]


def test_threshold_selection_respects_precision_floor_and_tie_breakers() -> None:
    # Crafted example from theory checkpoint:
    # 10 positives, 90 negatives; threshold 0.8 gives TP=5, FP=2 (prec=5/7=0.714, rec=0.50)
    # threshold 0.4 gives TP=8, FP=12 (prec=8/20=0.40, rec=0.80)
    y_true = np.array([1] * 10 + [0] * 90)
    scores = np.array([0.8] * 5 + [0.4] * 3 + [0.1] * 2 + [0.8] * 2 + [0.4] * 10 + [0.1] * 78)

    decision = select_threshold_with_precision_floor(
        y_true=y_true, y_score=scores, precision_floor=0.70, min_positive_predictions=1
    )
    assert decision.criterion_met is True
    assert decision.threshold == 0.8
    assert decision.validation_precision == round(5 / 7, 6)
    assert decision.validation_recall == 0.5


def test_threshold_selection_returns_none_when_no_threshold_meets_floor() -> None:
    y_true = np.array([0, 0, 0, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    decision = select_threshold_with_precision_floor(
        y_true=y_true, y_score=scores, precision_floor=0.70, min_positive_predictions=1
    )
    assert decision.criterion_met is False
    assert decision.threshold is None
    assert decision.validation_precision is None
    assert decision.validation_recall is None


def test_binary_metrics_reports_ap_and_trapezoidal_pr_auc_separately() -> None:
    y_true = np.array([1, 1, 0, 1, 0, 0])
    y_score = np.array([0.95, 0.80, 0.60, 0.55, 0.30, 0.10])
    metrics = compute_binary_metrics(y_true, y_score, threshold=0.55, precision_floor=0.70)
    assert "average_precision" in metrics
    assert "trapezoidal_pr_auc" in metrics
    assert metrics["operating_point"] is not None
    assert metrics["operating_point"]["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 3}
    assert metrics["operating_point"]["floor_achieved"] is True
