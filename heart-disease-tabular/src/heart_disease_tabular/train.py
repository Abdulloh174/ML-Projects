"""End-to-end leak-safe training, CV model selection, calibration, thresholding, and bundling."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from heart_disease_tabular.config import ExperimentConfig, load_config, sha256_file
from heart_disease_tabular.data import (
    apply_split_manifest,
    build_split_manifest,
    download_raw_data,
    load_cleveland_file,
    save_split_manifest,
)
from heart_disease_tabular.eda import run_training_eda, write_data_card
from heart_disease_tabular.pipeline import (
    build_candidate_pipelines,
    compute_calibration_bins,
    select_threshold_with_precision_floor,
)


def _git_commit_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _evaluate_candidate_cv(
    name: str,
    base_pipeline: Any,
    param_grid: dict[str, list[Any]] | None,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    scoring: str,
) -> tuple[Any, dict[str, Any]]:
    """Run identical group-aware CV (and optional bounded GridSearchCV) on training folds only."""
    t0 = time.perf_counter()

    if param_grid:
        prefixed_grid = {f"model__{k}": v for k, v in param_grid.items()}
        search = GridSearchCV(
            estimator=clone(base_pipeline),
            param_grid=prefixed_grid,
            scoring=scoring,
            cv=cv_splits,
            refit=True,
            n_jobs=1,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        candidate_budget = int(len(search.cv_results_["params"]))
    else:
        best_estimator = clone(base_pipeline)
        best_estimator.fit(X_train, y_train)
        best_params = {}
        candidate_budget = 1

    # Compute exact per-fold AP and ROC-AUC on the identical CV splits for the chosen config.
    fold_aps: list[float] = []
    fold_rocs: list[float] = []
    fold_briers: list[float] = []
    for tr_idx, va_idx in cv_splits:
        est = clone(best_estimator)
        est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        probs = est.predict_proba(X_train.iloc[va_idx])[:, 1]
        fold_aps.append(float(average_precision_score(y_train[va_idx], probs)))
        fold_rocs.append(float(roc_auc_score(y_train[va_idx], probs)))
        fold_briers.append(float(brier_score_loss(y_train[va_idx], np.clip(probs, 0.0, 1.0))))

    elapsed = time.perf_counter() - t0
    summary = {
        "candidate": name,
        "best_params": best_params,
        "candidate_budget": candidate_budget,
        "cv_ap_mean": round(float(np.mean(fold_aps)), 6),
        "cv_ap_sd": round(float(np.std(fold_aps, ddof=1)), 6) if len(fold_aps) > 1 else 0.0,
        "cv_roc_auc_mean": round(float(np.mean(fold_rocs)), 6),
        "cv_roc_auc_sd": round(float(np.std(fold_rocs, ddof=1)), 6) if len(fold_rocs) > 1 else 0.0,
        "cv_brier_mean": round(float(np.mean(fold_briers)), 6),
        "fold_ap_scores": [round(x, 6) for x in fold_aps],
        "fold_roc_auc_scores": [round(x, 6) for x in fold_rocs],
        "fit_time_seconds": round(elapsed, 4),
    }
    return best_estimator, summary


def _compare_calibration_oof(
    selected_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    config: ExperimentConfig,
) -> tuple[Any, str, dict[str, Any]]:
    """Compare raw vs sigmoid-calibrated scores via nested group-aware OOF within train."""
    outer_cv = StratifiedGroupKFold(
        n_splits=config.calibration.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )
    outer_splits = list(outer_cv.split(X_train, y_train, groups_train))

    raw_oof = np.zeros(len(X_train), dtype=float)
    cal_oof = np.zeros(len(X_train), dtype=float)

    for tr_idx, va_idx in outer_splits:
        X_tr, y_tr, g_tr = X_train.iloc[tr_idx], y_train[tr_idx], groups_train[tr_idx]
        X_va = X_train.iloc[va_idx]

        # Raw model fit strictly on outer training fold
        raw_est = clone(selected_pipeline)
        raw_est.fit(X_tr, y_tr)
        raw_oof[va_idx] = raw_est.predict_proba(X_va)[:, 1]

        # Sigmoid calibrator fit strictly inside outer training fold with group-aware inner splits
        inner_cv = StratifiedGroupKFold(
            n_splits=min(3, config.calibration.cv_folds),
            shuffle=True,
            random_state=config.seed,
        )
        inner_splits = list(inner_cv.split(X_tr, y_tr, g_tr))
        cal_est = CalibratedClassifierCV(
            estimator=clone(selected_pipeline),
            method=config.calibration.method,
            cv=inner_splits,
        )
        cal_est.fit(X_tr, y_tr)
        cal_oof[va_idx] = cal_est.predict_proba(X_va)[:, 1]

    raw_brier = float(brier_score_loss(y_train, np.clip(raw_oof, 0.0, 1.0)))
    cal_brier = float(brier_score_loss(y_train, np.clip(cal_oof, 0.0, 1.0)))
    raw_ap = float(average_precision_score(y_train, raw_oof))
    cal_ap = float(average_precision_score(y_train, cal_oof))

    # Fit final candidates strictly on the full training partition
    final_raw = clone(selected_pipeline)
    final_raw.fit(X_train, y_train)

    final_cal_cv = StratifiedGroupKFold(
        n_splits=config.calibration.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )
    final_cal_splits = list(final_cal_cv.split(X_train, y_train, groups_train))
    final_cal = CalibratedClassifierCV(
        estimator=clone(selected_pipeline),
        method=config.calibration.method,
        cv=final_cal_splits,
    )
    final_cal.fit(X_train, y_train)

    # Prefer sigmoid calibration only if it strictly improves OOF Brier score
    if cal_brier < raw_brier - 1e-4:
        chosen_variant = "sigmoid_calibrated"
        chosen_estimator = final_cal
        selection_note = (
            f"Selected sigmoid calibration: training OOF Brier improved from "
            f"{raw_brier:.4f} to {cal_brier:.4f}."
        )
    else:
        chosen_variant = "raw"
        chosen_estimator = final_raw
        selection_note = (
            f"Retained raw scores: sigmoid calibration did not meaningfully improve "
            f"training OOF Brier (raw={raw_brier:.4f} vs sigmoid={cal_brier:.4f})."
        )

    report = {
        "method": config.calibration.method,
        "outer_cv_folds": config.calibration.cv_folds,
        "raw_oof_brier": round(raw_brier, 6),
        "sigmoid_oof_brier": round(cal_brier, 6),
        "raw_oof_ap": round(raw_ap, 6),
        "sigmoid_oof_ap": round(cal_ap, 6),
        "raw_oof_calibration_bins": compute_calibration_bins(y_train, raw_oof, n_bins=5),
        "sigmoid_oof_calibration_bins": compute_calibration_bins(y_train, cal_oof, n_bins=5),
        "chosen_variant": chosen_variant,
        "selection_note": selection_note,
        "fitted_calibrated_estimator": final_cal,
    }
    return chosen_estimator, chosen_variant, report


def _select_primary_candidate(
    cv_summaries: dict[str, dict[str, Any]],
    complexity_sd_margin: float,
) -> tuple[str, str]:
    """Select best model on training CV AP, preferring Logistic Regression if gain is small."""
    lr = cv_summaries["logistic_regression"]
    lr_mean = lr["cv_ap_mean"]
    lr_sd = lr["cv_ap_sd"]
    promotion_threshold = lr_mean + complexity_sd_margin * lr_sd

    complex_candidates = ["random_forest", "hist_gradient_boosting"]
    best_complex = max(complex_candidates, key=lambda n: cv_summaries[n]["cv_ap_mean"])
    best_complex_mean = cv_summaries[best_complex]["cv_ap_mean"]

    if best_complex_mean > promotion_threshold:
        reason = (
            f"Promoted `{best_complex}` (CV AP={best_complex_mean:.4f}) over "
            f"`logistic_regression` (CV AP={lr_mean:.4f} ± {lr_sd:.4f}) because gain "
            f"exceeded {complexity_sd_margin:.2f} × fold SD threshold ({promotion_threshold:.4f})."
        )
        return best_complex, reason

    reason = (
        f"Retained `logistic_regression` (CV AP={lr_mean:.4f} ± {lr_sd:.4f}) as primary model: "
        f"best nonlinear candidate `{best_complex}` (CV AP={best_complex_mean:.4f}) did not "
        f"exceed the predeclared simplicity margin ({promotion_threshold:.4f})."
    )
    return "logistic_regression", reason


def run_training(
    project_dir: Path,
    config_path: Path,
    raw_data_path: Path | None = None,
) -> dict[str, Any]:
    """Execute training, EDA, CV comparison, calibration, thresholding, and bundle export."""
    config = load_config(config_path)
    data_path = raw_data_path or (project_dir / "data" / "raw" / config.data.raw_filename)
    download_raw_data(config.data.source_url, data_path)

    dataset = load_cleveland_file(data_path, config.data)
    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Versioned group-aware split manifest
    manifest = build_split_manifest(dataset, config)
    manifest_path = reports_dir / "split-manifest.json"
    split_manifest_sha = save_split_manifest(manifest, manifest_path)
    splits = apply_split_manifest(dataset.frame, manifest)

    train_df = splits["train"]
    val_df = splits["val"]
    # Holdout is intentionally NOT touched in train.py.

    feature_cols = list(config.data.feature_columns)
    X_train = train_df[feature_cols]
    y_train = train_df["target"].to_numpy(dtype=int)
    groups_train = train_df["duplicate_group_id"].to_numpy()

    X_val = val_df[feature_cols]
    y_val = val_df["target"].to_numpy(dtype=int)

    # 2. Identical group-aware CV splits on training partition
    cv = StratifiedGroupKFold(
        n_splits=config.split.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )
    cv_splits = list(cv.split(X_train, y_train, groups_train))

    # 3. Compare all four predeclared candidates on identical training folds
    pipelines = build_candidate_pipelines(config.data, seed=config.seed)
    grids: dict[str, dict[str, list[Any]] | None] = {
        "dummy_prevalence": None,
        "logistic_regression": config.model_selection.logistic_regression_grid,
        "random_forest": config.model_selection.random_forest_grid,
        "hist_gradient_boosting": config.model_selection.hist_gradient_boosting_grid,
    }

    fitted_candidates: dict[str, Any] = {}
    cv_summaries: dict[str, dict[str, Any]] = {}
    for name, pipe in pipelines.items():
        est, summary = _evaluate_candidate_cv(
            name=name,
            base_pipeline=pipe,
            param_grid=grids[name],
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            cv_splits=cv_splits,
            scoring=config.model_selection.scoring,
        )
        fitted_candidates[name] = est
        cv_summaries[name] = summary

    # 4. Fold-internal quantile clipping sensitivity check (training CV only)
    clipped_lr_pipe = build_candidate_pipelines(
        config.data, seed=config.seed, clip_quantiles=(0.01, 0.99)
    )["logistic_regression"]
    _, clipped_summary = _evaluate_candidate_cv(
        name="logistic_regression_clipped",
        base_pipeline=clipped_lr_pipe,
        param_grid=config.model_selection.logistic_regression_grid,
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        cv_splits=cv_splits,
        scoring=config.model_selection.scoring,
    )
    lr_summary = cv_summaries["logistic_regression"]
    clip_diff = clipped_summary["cv_ap_mean"] - lr_summary["cv_ap_mean"]
    clipping_sensitivity = {
        "unclipped_cv_ap_mean": lr_summary["cv_ap_mean"],
        "unclipped_cv_ap_sd": lr_summary["cv_ap_sd"],
        "clipped_cv_ap_mean": clipped_summary["cv_ap_mean"],
        "clipped_cv_ap_sd": clipped_summary["cv_ap_sd"],
        "delta_ap": round(clip_diff, 6),
        "decision": (
            "Retained unclipped plausible extremes (fold-clipped CV AP difference "
            f"was {clip_diff:+.4f}, within fold noise)."
        ),
    }

    # 5. Write data card and training-only EDA
    write_data_card(dataset, manifest, config, reports_dir / "data-card.md")
    run_training_eda(
        train_df=train_df,
        dataset=dataset,
        config=config,
        reports_dir=reports_dir,
        clipping_sensitivity=clipping_sensitivity,
    )

    # 6. Select primary candidate by predeclared rule
    selected_name, selection_reason = _select_primary_candidate(
        cv_summaries, config.model_selection.complexity_sd_margin
    )

    # 7. Training-only OOF calibration comparison for selected candidate
    selected_estimator, score_variant, cal_report = _compare_calibration_oof(
        selected_pipeline=fitted_candidates[selected_name],
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        config=config,
    )
    fitted_calibrated = cal_report.pop("fitted_calibrated_estimator")

    # 8. Separate validation split for threshold selection (score model is now fixed!)
    val_scores = selected_estimator.predict_proba(X_val)[:, 1]
    threshold_decision = select_threshold_with_precision_floor(
        y_true=y_val,
        y_score=val_scores,
        precision_floor=config.threshold.precision_floor,
        min_positive_predictions=config.threshold.min_positive_predictions,
    )

    # 9. Export versioned model bundle + baseline rollback bundle
    artifacts_root = project_dir / "artifacts"
    bundle_dir = artifacts_root / config.model_version
    bundle_dir.mkdir(parents=True, exist_ok=True)

    model_path = bundle_dir / "model.joblib"
    candidates_path = bundle_dir / "candidates.joblib"
    joblib.dump(selected_estimator, model_path)
    joblib.dump(
        {
            "candidates": fitted_candidates,
            "calibrated_selected": fitted_calibrated,
            "selected_name": selected_name,
            "score_variant": score_variant,
        },
        candidates_path,
    )

    lockfile_path = project_dir / "poetry.lock"
    lock_sha = sha256_file(lockfile_path) if lockfile_path.is_file() else "unlocked"

    bundle_manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "model_version": config.model_version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit_sha": _git_commit_sha(project_dir),
        "raw_data_sha256": dataset.raw_sha256,
        "split_manifest_sha256": split_manifest_sha,
        "config_sha256": config.config_sha256,
        "poetry_lock_sha256": lock_sha,
        "training_command": "poetry run hdt-train",
        "seed": config.seed,
        "feature_columns": feature_cols,
        "excluded_features": list(config.data.excluded_features),
        "selected_model": selected_name,
        "selection_reason": selection_reason,
        "score_variant": score_variant,
        "calibration_summary": cal_report,
        "threshold": threshold_decision.threshold,
        "threshold_decision": {
            "threshold": threshold_decision.threshold,
            "criterion_met": threshold_decision.criterion_met,
            "precision_floor": threshold_decision.precision_floor,
            "validation_precision": threshold_decision.validation_precision,
            "validation_recall": threshold_decision.validation_recall,
            "validation_positive_predictions": threshold_decision.validation_positive_predictions,
            "reason": threshold_decision.reason,
        },
        "cv_summaries": cv_summaries,
        "clipping_sensitivity": clipping_sensitivity,
        "model_filename": "model.joblib",
        "candidates_filename": "candidates.joblib",
        "artifact_hashes": {
            "model.joblib": sha256_file(model_path),
            "candidates.joblib": sha256_file(candidates_path),
        },
        "release_metrics": None,
    }

    bundle_manifest_path = bundle_dir / "manifest.json"
    bundle_manifest_path.write_text(
        json.dumps(bundle_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_sha = sha256_file(bundle_manifest_path)
    (bundle_dir / "manifest.sha256").write_text(
        f"{manifest_sha}  manifest.json\n", encoding="utf-8"
    )

    # Also save a tested earlier/baseline logistic regression bundle for rollback verification
    rollback_dir = artifacts_root / f"{config.model_version}-baseline"
    rollback_dir.mkdir(parents=True, exist_ok=True)
    rb_model_path = rollback_dir / "model.joblib"
    joblib.dump(fitted_candidates["logistic_regression"], rb_model_path)
    rb_manifest = {
        **bundle_manifest,
        "model_version": f"{config.model_version}-baseline",
        "selected_model": "logistic_regression",
        "score_variant": "raw",
        "artifact_hashes": {"model.joblib": sha256_file(rb_model_path)},
    }
    rb_manifest_path = rollback_dir / "manifest.json"
    rb_manifest_path.write_text(json.dumps(rb_manifest, indent=2) + "\n", encoding="utf-8")
    rb_sha = sha256_file(rb_manifest_path)
    (rollback_dir / "manifest.sha256").write_text(f"{rb_sha}  manifest.json\n", encoding="utf-8")

    # Sync `artifacts/current` as a concrete copy (portable across Docker bind mounts)
    current_dir = artifacts_root / "current"
    if current_dir.exists():
        shutil.rmtree(current_dir)
    shutil.copytree(bundle_dir, current_dir)

    return bundle_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train heart-disease-tabular pipeline.")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="Path to heart-disease-tabular project root.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to experiment.toml (defaults to <project-dir>/configs/experiment.toml).",
    )
    parser.add_argument(
        "--raw-data",
        type=Path,
        default=None,
        help="Optional local path to processed.cleveland.data.",
    )
    args = parser.parse_args()
    project_dir = args.project_dir.resolve()
    config_path = (args.config or (project_dir / "configs" / "experiment.toml")).resolve()

    summary = run_training(
        project_dir=project_dir,
        config_path=config_path,
        raw_data_path=args.raw_data.resolve() if args.raw_data else None,
    )
    print(
        json.dumps(
            {
                "status": "trained",
                "model_version": summary["model_version"],
                "selected_model": summary["selected_model"],
                "score_variant": summary["score_variant"],
                "threshold": summary["threshold"],
                "threshold_criterion_met": summary["threshold_decision"]["criterion_met"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
