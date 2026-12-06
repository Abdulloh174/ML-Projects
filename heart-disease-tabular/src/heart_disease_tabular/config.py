"""Typed configuration loader and hashing utilities."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def sha256_bytes(payload: bytes) -> str:
    """Return the hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True)
class DataConfig:
    source_url: str
    uci_landing_url: str
    license: str
    raw_filename: str
    expected_rows: int
    raw_columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    excluded_features: tuple[str, ...]
    target_column: str
    valid_categories: dict[str, tuple[int, ...]]
    plausible_ranges: dict[str, tuple[float, float]]

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self.numeric_features + self.categorical_features


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float
    val_fraction: float
    holdout_fraction: float
    cv_folds: int


@dataclass(frozen=True)
class ModelSelectionConfig:
    scoring: str
    complexity_sd_margin: float
    logistic_regression_grid: dict[str, list[Any]]
    random_forest_grid: dict[str, list[Any]]
    hist_gradient_boosting_grid: dict[str, list[Any]]


@dataclass(frozen=True)
class CalibrationConfig:
    cv_folds: int
    method: str


@dataclass(frozen=True)
class ThresholdConfig:
    precision_floor: float
    min_positive_predictions: int


@dataclass(frozen=True)
class ServingConfig:
    host: str
    port: int
    max_body_bytes: int
    benchmark_warmup_requests: int
    benchmark_measured_requests: int


@dataclass(frozen=True)
class ExperimentConfig:
    project_name: str
    model_version: str
    seed: int
    config_path: Path
    config_sha256: str
    data: DataConfig
    split: SplitConfig
    model_selection: ModelSelectionConfig
    calibration: CalibrationConfig
    threshold: ThresholdConfig
    serving: ServingConfig


def load_config(config_path: Path) -> ExperimentConfig:
    """Load and validate an experiment TOML configuration file."""
    resolved = config_path.resolve()
    raw_bytes = resolved.read_bytes()
    parsed = tomllib.loads(raw_bytes.decode("utf-8"))

    data_sec = parsed["data"]
    data_cfg = DataConfig(
        source_url=str(data_sec["source_url"]),
        uci_landing_url=str(data_sec["uci_landing_url"]),
        license=str(data_sec["license"]),
        raw_filename=str(data_sec["raw_filename"]),
        expected_rows=int(data_sec["expected_rows"]),
        raw_columns=tuple(data_sec["raw_columns"]),
        numeric_features=tuple(data_sec["numeric_features"]),
        categorical_features=tuple(data_sec["categorical_features"]),
        excluded_features=tuple(data_sec["excluded_features"]),
        target_column=str(data_sec["target_column"]),
        valid_categories={
            k: tuple(int(v) for v in vals)
            for k, vals in data_sec["valid_categories"].items()
        },
        plausible_ranges={
            k: (float(vals[0]), float(vals[1]))
            for k, vals in data_sec["plausible_ranges"].items()
        },
    )

    split_sec = parsed["split"]
    split_cfg = SplitConfig(
        train_fraction=float(split_sec["train_fraction"]),
        val_fraction=float(split_sec["val_fraction"]),
        holdout_fraction=float(split_sec["holdout_fraction"]),
        cv_folds=int(split_sec["cv_folds"]),
    )

    ms_sec = parsed["model_selection"]
    ms_cfg = ModelSelectionConfig(
        scoring=str(ms_sec["scoring"]),
        complexity_sd_margin=float(ms_sec["complexity_sd_margin"]),
        logistic_regression_grid=dict(ms_sec["logistic_regression"]),
        random_forest_grid=dict(ms_sec["random_forest"]),
        hist_gradient_boosting_grid=dict(ms_sec["hist_gradient_boosting"]),
    )

    cal_sec = parsed["calibration"]
    cal_cfg = CalibrationConfig(
        cv_folds=int(cal_sec["cv_folds"]),
        method=str(cal_sec["method"]),
    )

    thr_sec = parsed["threshold"]
    thr_cfg = ThresholdConfig(
        precision_floor=float(thr_sec["precision_floor"]),
        min_positive_predictions=int(thr_sec["min_positive_predictions"]),
    )

    srv_sec = parsed["serving"]
    srv_cfg = ServingConfig(
        host=str(srv_sec["host"]),
        port=int(srv_sec["port"]),
        max_body_bytes=int(srv_sec["max_body_bytes"]),
        benchmark_warmup_requests=int(srv_sec["benchmark_warmup_requests"]),
        benchmark_measured_requests=int(srv_sec["benchmark_measured_requests"]),
    )

    proj_sec = parsed["project"]
    return ExperimentConfig(
        project_name=str(proj_sec["name"]),
        model_version=str(proj_sec["model_version"]),
        seed=int(proj_sec["seed"]),
        config_path=resolved,
        config_sha256=sha256_bytes(raw_bytes),
        data=data_cfg,
        split=split_cfg,
        model_selection=ms_cfg,
        calibration=cal_cfg,
        threshold=thr_cfg,
        serving=srv_cfg,
    )
