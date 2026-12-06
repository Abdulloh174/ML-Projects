"""Leak-safe preprocessing pipelines, candidate estimators, metrics, and threshold rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heart_disease_tabular.config import DataConfig


class FoldQuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to quantiles learned strictly inside the training fold."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> FoldQuantileClipper:
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


def build_preprocessor(
    data_config: DataConfig,
    scale_numeric: bool,
    clip_quantiles: tuple[float, float] | None = None,
) -> ColumnTransformer:
    """Create a leak-safe ColumnTransformer for the 7 pre-reference features."""
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if clip_quantiles is not None:
        numeric_steps.append(
            (
                "clipper",
                FoldQuantileClipper(
                    lower_quantile=clip_quantiles[0],
                    upper_quantile=clip_quantiles[1],
                ),
            )
        )
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64,
            ),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), list(data_config.numeric_features)),
            ("categorical", Pipeline(categorical_steps), list(data_config.categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_candidate_pipelines(
    data_config: DataConfig,
    seed: int,
    clip_quantiles: tuple[float, float] | None = None,
) -> dict[str, Pipeline]:
    """Return the four predeclared candidate scikit-learn pipelines."""
    return {
        "dummy_prevalence": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        data_config, scale_numeric=False, clip_quantiles=clip_quantiles
                    ),
                ),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        data_config, scale_numeric=True, clip_quantiles=clip_quantiles
                    ),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        data_config, scale_numeric=False, clip_quantiles=clip_quantiles
                    ),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        data_config, scale_numeric=False, clip_quantiles=clip_quantiles
                    ),
                ),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


@dataclass(frozen=True)
class ThresholdDecision:
    """Result of applying the precision-floor threshold rule on validation scores."""

    threshold: float | None
    criterion_met: bool
    precision_floor: float
    validation_precision: float | None
    validation_recall: float | None
    validation_positive_predictions: int
    reason: str


def select_threshold_with_precision_floor(
    y_true: np.ndarray,
    y_score: np.ndarray,
    precision_floor: float = 0.70,
    min_positive_predictions: int = 1,
) -> ThresholdDecision:
    """Select the highest-recall threshold achieving precision >= precision_floor.

    Tie-breaking order (per project spec):
      1. Highest recall
      2. Highest precision
      3. Highest threshold
    Requires at least `min_positive_predictions` predicted positives.
    Returns `threshold=None` if no candidate threshold satisfies the floor.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    total_positives = int(y_true_arr.sum())
    if total_positives == 0:
        return ThresholdDecision(
            threshold=None,
            criterion_met=False,
            precision_floor=precision_floor,
            validation_precision=None,
            validation_recall=None,
            validation_positive_predictions=0,
            reason="Validation split has zero positive examples.",
        )

    candidate_thresholds = np.unique(y_score_arr)
    best: tuple[float, float, float, int] | None = None  # (recall, precision, threshold, n_pred)

    for thr in candidate_thresholds:
        preds = (y_score_arr >= thr).astype(int)
        n_pred = int(preds.sum())
        if n_pred < min_positive_predictions:
            continue
        tp = int(((preds == 1) & (y_true_arr == 1)).sum())
        precision = tp / n_pred
        recall = tp / total_positives
        if precision + 1e-12 < precision_floor:
            continue
        key = (recall, precision, float(thr), n_pred)
        if best is None or key[:3] > best[:3]:
            best = key

    if best is None:
        return ThresholdDecision(
            threshold=None,
            criterion_met=False,
            precision_floor=precision_floor,
            validation_precision=None,
            validation_recall=None,
            validation_positive_predictions=0,
            reason=(
                f"No threshold achieved precision >= {precision_floor:.2f} with at least "
                f"{min_positive_predictions} positive prediction(s); serving remains score-only."
            ),
        )

    best_recall, best_precision, best_thr, best_n_pred = best
    return ThresholdDecision(
        threshold=round(best_thr, 6),
        criterion_met=True,
        precision_floor=precision_floor,
        validation_precision=round(best_precision, 6),
        validation_recall=round(best_recall, 6),
        validation_positive_predictions=best_n_pred,
        reason=(
            f"Selected threshold={best_thr:.6f} maximizing validation recall ({best_recall:.4f}) "
            f"at precision={best_precision:.4f} >= {precision_floor:.2f}."
        ),
    )


def compute_calibration_bins(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 5,
) -> list[dict[str, Any]]:
    """Compute uniform-width calibration bins with explicit support counts."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        low, high = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (y_score_arr >= low) & (y_score_arr <= high)
        else:
            mask = (y_score_arr >= low) & (y_score_arr < high)
        count = int(mask.sum())
        bins.append(
            {
                "bin_index": i,
                "bin_lower": round(low, 4),
                "bin_upper": round(high, 4),
                "count": count,
                "mean_predicted_score": round(float(y_score_arr[mask].mean()), 6)
                if count > 0
                else None,
                "observed_positive_rate": round(float(y_true_arr[mask].mean()), 6)
                if count > 0
                else None,
            }
        )
    return bins


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
    precision_floor: float | None = None,
) -> dict[str, Any]:
    """Compute ranking, calibration, and optional threshold metrics with separate AP and PR-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    n_rows = int(len(y_true_arr))
    n_pos = int(y_true_arr.sum())
    n_neg = n_rows - n_pos

    roc_auc = float(roc_auc_score(y_true_arr, y_score_arr)) if (n_pos > 0 and n_neg > 0) else None
    avg_precision = float(average_precision_score(y_true_arr, y_score_arr)) if n_pos > 0 else None

    if n_pos > 0:
        pr_prec, pr_rec, _ = precision_recall_curve(y_true_arr, y_score_arr)
        order = np.argsort(pr_rec)
        trapezoidal_pr_auc = float(auc(pr_rec[order], pr_prec[order]))
    else:
        trapezoidal_pr_auc = None

    brier = float(brier_score_loss(y_true_arr, np.clip(y_score_arr, 0.0, 1.0)))

    result: dict[str, Any] = {
        "rows": n_rows,
        "positives": n_pos,
        "negatives": n_neg,
        "prevalence": round(n_pos / n_rows, 6) if n_rows else 0.0,
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "average_precision": round(avg_precision, 6) if avg_precision is not None else None,
        "trapezoidal_pr_auc": (
            round(trapezoidal_pr_auc, 6) if trapezoidal_pr_auc is not None else None
        ),
        "brier_score": round(brier, 6),
        "calibration_bins": compute_calibration_bins(y_true_arr, y_score_arr, n_bins=5),
    }

    if threshold is not None:
        preds = (y_score_arr >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, preds, labels=[0, 1]).ravel()
        pred_pos = int(tp + fp)
        precision = float(tp / pred_pos) if pred_pos > 0 else None
        recall = float(tp / n_pos) if n_pos > 0 else None
        floor_met = (
            bool(precision is not None and precision + 1e-12 >= precision_floor)
            if precision_floor is not None
            else None
        )
        result["operating_point"] = {
            "threshold": round(float(threshold), 6),
            "predicted_positives": pred_pos,
            "precision": round(precision, 6) if precision is not None else None,
            "recall": round(recall, 6) if recall is not None else None,
            "precision_floor": precision_floor,
            "floor_achieved": floor_met,
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        }
    else:
        result["operating_point"] = None

    return result


def compute_slice_metrics(
    frame: pd.DataFrame,
    y_score: np.ndarray,
    threshold: float | None,
) -> dict[str, list[dict[str, Any]]]:
    """Compute prespecified age-band (<50, 50-59, >=60) and UCI recorded-sex slice summaries."""
    work = frame.copy()
    work["score"] = np.asarray(y_score, dtype=float)
    work["pred"] = (work["score"] >= threshold).astype(int) if threshold is not None else np.nan

    age_labels = pd.cut(
        work["age"],
        bins=[-np.inf, 49.999999, 59.999999, np.inf],
        labels=["<50", "50-59", ">=60"],
    )
    work["age_band"] = age_labels.astype(str)
    work["sex_code"] = (
        work["sex"].map({0.0: "0 (UCI female)", 1.0: "1 (UCI male)"}).fillna("missing")
    )

    def summarize(group_col: str, ordered_keys: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key in ordered_keys:
            sub = work[work[group_col] == key]
            count = int(len(sub))
            pos = int(sub["target"].sum()) if count > 0 else 0
            stable_recall = pos >= 5
            if threshold is not None and count > 0:
                preds = sub["pred"].astype(int)
                pred_pos = int(preds.sum())
                tp = int(((preds == 1) & (sub["target"] == 1)).sum())
                fp = int(((preds == 1) & (sub["target"] == 0)).sum())
                fn = int(((preds == 0) & (sub["target"] == 1)).sum())
                recall = round(tp / pos, 4) if pos > 0 else None
                precision = round(tp / pred_pos, 4) if pred_pos > 0 else None
            else:
                pred_pos = None
                fp = None
                fn = None
                recall = None
                precision = None

            rows.append(
                {
                    "slice": key,
                    "count": count,
                    "positive_count": pos,
                    "predicted_positive_count": pred_pos,
                    "false_negatives": fn,
                    "false_positives": fp,
                    "recall": recall,
                    "precision": precision,
                    "recall_stability_note": (
                        "Sufficient positives (>=5)"
                        if stable_recall
                        else "Too small (<5 positives) for stable recall comparisons"
                    ),
                }
            )
        return rows

    return {
        "age_band": summarize("age_band", ["<50", "50-59", ">=60"]),
        "recorded_sex": summarize("sex_code", ["0 (UCI female)", "1 (UCI male)"]),
    }
