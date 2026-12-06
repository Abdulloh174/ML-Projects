"""UCI Cleveland dataset ingestion, schema validation, duplicate audit, and group-aware splits."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from heart_disease_tabular.config import DataConfig, ExperimentConfig, sha256_bytes, sha256_file

VALID_RAW_TARGETS = frozenset({0, 1, 2, 3, 4})


@dataclass(frozen=True)
class ParsedDataset:
    """Validated modeling table paired with raw-file provenance metadata."""

    frame: pd.DataFrame
    raw_sha256: str
    raw_row_count: int
    raw_missing_counts: dict[str, int]
    raw_target_distribution: dict[str, int]
    duplicate_audit: dict[str, Any]


def download_raw_data(source_url: str, destination: Path, force: bool = False) -> Path:
    """Download the public UCI processed.cleveland.data file if not already cached."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        return destination

    tmp_path = destination.with_suffix(".tmp")
    req = urllib.request.Request(source_url, headers={"User-Agent": "heart-disease-tabular/0.1"})
    with urllib.request.urlopen(req, timeout=30) as response:
        payload = response.read()
    tmp_path.write_bytes(payload)
    tmp_path.replace(destination)
    return destination


def _validate_target_series(raw_num: pd.Series) -> pd.Series:
    """Validate UCI angiographic target `num` in {0, 1, 2, 3, 4} and map 1..4 -> 1."""
    if raw_num.isna().any():
        raise ValueError("Target column 'num' contains missing values.")

    numeric = pd.to_numeric(raw_num, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Target column 'num' contains non-numeric or non-finite values.")

    if not np.all(np.isclose(numeric, np.round(numeric))):
        raise ValueError("Target column 'num' must contain integer codes in {0, 1, 2, 3, 4}.")

    int_vals = numeric.round().astype(int)
    unknown = sorted(set(int_vals.unique()) - VALID_RAW_TARGETS)
    if unknown:
        raise ValueError(f"Unknown target code(s) in 'num': {unknown}. Expected 0..4.")

    return (int_vals > 0).astype(int)


def _validate_numeric_column(
    series: pd.Series,
    col_name: str,
    bounds: tuple[float, float],
) -> pd.Series:
    """Convert numeric feature to float64 and reject non-numeric, infinite, or out-of-range rows."""
    converted = pd.to_numeric(series, errors="coerce")
    # Any value that was non-null originally but failed numeric conversion is invalid
    invalid_mask = series.notna() & converted.isna()
    if invalid_mask.any():
        bad_examples = series[invalid_mask].unique()[:5].tolist()
        raise ValueError(f"Column '{col_name}' contains non-numeric values: {bad_examples}")

    valid_vals = converted.dropna().to_numpy(dtype=float)
    if not np.isfinite(valid_vals).all():
        raise ValueError(f"Column '{col_name}' contains non-finite values.")

    low, high = bounds
    out_of_range = converted.notna() & ((converted < low) | (converted > high))
    if out_of_range.any():
        bad_vals = converted[out_of_range].tolist()[:5]
        raise ValueError(
            f"Column '{col_name}' has values outside plausible bounds [{low}, {high}]: {bad_vals}"
        )

    return converted.astype("float64")


def _validate_categorical_column(
    series: pd.Series,
    col_name: str,
    allowed_codes: tuple[int, ...],
) -> pd.Series:
    """Validate UCI integer-coded categorical feature while preserving missing values as NaN."""
    converted = pd.to_numeric(series, errors="coerce")
    invalid_mask = series.notna() & converted.isna()
    if invalid_mask.any():
        bad_examples = series[invalid_mask].unique()[:5].tolist()
        raise ValueError(f"Column '{col_name}' contains non-numeric category codes: {bad_examples}")

    non_null = converted.dropna()
    if not np.all(np.isclose(non_null, np.round(non_null))):
        raise ValueError(f"Column '{col_name}' must contain integer category codes.")

    allowed_set = set(allowed_codes)
    observed = {int(round(v)) for v in non_null.unique()}
    unknown = sorted(observed - allowed_set)
    if unknown:
        raise ValueError(
            f"Column '{col_name}' contains unknown UCI category code(s): {unknown}. "
            f"Allowed: {sorted(allowed_set)}"
        )

    # Store as float64 with integer values or NaN so scikit-learn imputers/encoders work uniformly.
    result = converted.copy()
    result.loc[result.notna()] = result.loc[result.notna()].round()
    return result.astype("float64")


def assign_duplicate_groups(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> tuple[pd.Series, dict[str, Any]]:
    """Group identical normalized predictor rows so duplicates never straddle split partitions."""
    group_ids: list[str] = []
    for _, row in frame[list(feature_columns)].iterrows():
        canonical_parts: list[str] = []
        for col in feature_columns:
            val = row[col]
            if pd.isna(val):
                canonical_parts.append("<NA>")
            else:
                canonical_parts.append(f"{float(val):.6f}")
        key_bytes = "|".join(canonical_parts).encode("utf-8")
        group_ids.append(f"grp_{sha256_bytes(key_bytes)[:12]}")

    group_series = pd.Series(group_ids, index=frame.index, name="duplicate_group_id")

    temp = pd.DataFrame(
        {
            "source_row_key": frame["source_row_key"],
            "duplicate_group_id": group_series,
            "target": frame["target"],
        }
    )
    grouped = temp.groupby("duplicate_group_id", sort=True)
    duplicate_groups: list[dict[str, Any]] = []
    conflicting_groups: list[dict[str, Any]] = []

    for gid, grp in grouped:
        if len(grp) > 1:
            unique_targets = sorted(int(t) for t in grp["target"].unique())
            entry = {
                "duplicate_group_id": str(gid),
                "row_count": int(len(grp)),
                "source_row_keys": grp["source_row_key"].tolist(),
                "targets": [int(t) for t in grp["target"].tolist()],
                "has_conflicting_labels": len(unique_targets) > 1,
            }
            duplicate_groups.append(entry)
            if len(unique_targets) > 1:
                conflicting_groups.append(entry)

    audit = {
        "total_rows": int(len(frame)),
        "unique_feature_groups": int(group_series.nunique()),
        "duplicate_group_count": len(duplicate_groups),
        "rows_in_duplicate_groups": int(sum(g["row_count"] for g in duplicate_groups)),
        "conflicting_label_group_count": len(conflicting_groups),
        "duplicate_groups": duplicate_groups,
        "conflicting_groups": conflicting_groups,
        "handling_rule": (
            "All rows sharing identical normalized 7-feature predictor vectors are assigned "
            "the same duplicate_group_id and kept together within a single partition and CV fold. "
            "No duplicate rows are silently dropped; any label conflict is reported transparently."
        ),
    }
    return group_series, audit


def parse_cleveland_dataframe(
    raw_df: pd.DataFrame,
    data_config: DataConfig,
    raw_sha256: str = "in-memory-fixture",
) -> ParsedDataset:
    """Validate raw 14-column Cleveland data and retain only pre-reference predictors + target."""
    expected_cols = list(data_config.raw_columns)
    if list(raw_df.columns) != expected_cols:
        raise ValueError(
            f"Expected columns {expected_cols}, got {list(raw_df.columns)}."
        )

    if len(raw_df) == 0:
        raise ValueError("Input dataset is empty.")

    raw_missing_counts = {col: int(raw_df[col].isna().sum()) for col in expected_cols}

    target = _validate_target_series(raw_df[data_config.target_column])
    raw_num_ints = pd.to_numeric(raw_df[data_config.target_column]).round().astype(int)
    raw_target_distribution = {
        str(k): int(v) for k, v in raw_num_ints.value_counts().sort_index().items()
    }

    cleaned: dict[str, pd.Series] = {
        "source_row_key": pd.Series(
            [f"cleveland_row_{idx:03d}" for idx in range(len(raw_df))],
            index=raw_df.index,
            dtype="object",
        )
    }

    for col in data_config.numeric_features:
        cleaned[col] = _validate_numeric_column(
            raw_df[col], col, data_config.plausible_ranges[col]
        )

    for col in data_config.categorical_features:
        cleaned[col] = _validate_categorical_column(
            raw_df[col], col, data_config.valid_categories[col]
        )

    cleaned["target"] = target

    modeling_df = pd.DataFrame(cleaned)
    # Explicitly verify excluded columns and raw target `num` are absent from modeling columns.
    forbidden = set(data_config.excluded_features) | {data_config.target_column}
    overlap = forbidden.intersection(modeling_df.columns)
    if overlap:
        raise RuntimeError(f"Forbidden columns leaked into modeling table: {sorted(overlap)}")

    group_series, dup_audit = assign_duplicate_groups(modeling_df, data_config.feature_columns)
    modeling_df["duplicate_group_id"] = group_series

    return ParsedDataset(
        frame=modeling_df,
        raw_sha256=raw_sha256,
        raw_row_count=int(len(raw_df)),
        raw_missing_counts=raw_missing_counts,
        raw_target_distribution=raw_target_distribution,
        duplicate_audit=dup_audit,
    )


def load_cleveland_file(path: Path, data_config: DataConfig) -> ParsedDataset:
    """Read raw processed.cleveland.data from disk, compute SHA-256, and validate schema."""
    raw_sha256 = sha256_file(path)
    raw_df = pd.read_csv(
        path,
        header=None,
        names=list(data_config.raw_columns),
        na_values=["?", ""],
        keep_default_na=True,
        skipinitialspace=True,
        dtype=str,
    )
    return parse_cleveland_dataframe(raw_df, data_config=data_config, raw_sha256=raw_sha256)


def check_split_overlap(frame: pd.DataFrame, split_col: str = "split") -> dict[str, Any]:
    """Verify that zero source_row_keys and zero duplicate_group_ids cross split partitions."""
    splits = sorted(frame[split_col].unique().tolist())
    row_sets = {s: set(frame.loc[frame[split_col] == s, "source_row_key"]) for s in splits}
    group_sets = {s: set(frame.loc[frame[split_col] == s, "duplicate_group_id"]) for s in splits}

    row_overlaps: dict[str, int] = {}
    group_overlaps: dict[str, int] = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            pair = f"{s1}_vs_{s2}"
            row_overlaps[pair] = len(row_sets[s1] & row_sets[s2])
            group_overlaps[pair] = len(group_sets[s1] & group_sets[s2])

    passed = all(v == 0 for v in row_overlaps.values()) and all(
        v == 0 for v in group_overlaps.values()
    )
    if not passed:
        raise AssertionError(
            f"Split leakage detected! row_overlaps={row_overlaps}, group_overlaps={group_overlaps}"
        )

    return {
        "passed": passed,
        "row_key_overlaps": row_overlaps,
        "duplicate_group_overlaps": group_overlaps,
    }


def build_split_manifest(
    dataset: ParsedDataset,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Create a deterministic, group-aware, stratified ~60/20/20 train/val/holdout manifest."""
    frame = dataset.frame.copy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.seed)

    fold_ids = np.full(len(frame), -1, dtype=int)
    for fold_idx, (_, test_idx) in enumerate(
        splitter.split(
            frame[list(config.data.feature_columns)],
            frame["target"],
            frame["duplicate_group_id"],
        )
    ):
        fold_ids[test_idx] = fold_idx

    if (fold_ids < 0).any():
        raise RuntimeError("Failed to assign every row to a split fold.")

    # Fold 0 -> holdout (~20%), Fold 1 -> val (~20%), Folds 2..4 -> train (~60%)
    split_labels = np.where(
        fold_ids == 0,
        "holdout",
        np.where(fold_ids == 1, "val", "train"),
    )
    frame["split"] = split_labels
    overlap_checks = check_split_overlap(frame, split_col="split")

    split_summary: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "holdout"):
        sub = frame[frame["split"] == split_name]
        positives = int(sub["target"].sum())
        n_rows = int(len(sub))
        split_summary[split_name] = {
            "rows": n_rows,
            "fraction": round(n_rows / len(frame), 4),
            "positives": positives,
            "negatives": n_rows - positives,
            "prevalence": round(positives / n_rows, 4) if n_rows else 0.0,
            "unique_duplicate_groups": int(sub["duplicate_group_id"].nunique()),
        }

    records = [
        {
            "source_row_key": str(row["source_row_key"]),
            "duplicate_group_id": str(row["duplicate_group_id"]),
            "split": str(row["split"]),
        }
        for _, row in frame.iterrows()
    ]

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset": config.data.raw_filename,
        "raw_data_sha256": dataset.raw_sha256,
        "config_sha256": config.config_sha256,
        "seed": config.seed,
        "split_strategy": (
            "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) grouped by "
            "normalized 7-feature duplicate_group_id: fold 0 -> holdout (~20%), "
            "fold 1 -> val (~20%), folds 2-4 -> train (~60%)."
        ),
        "feature_columns": list(config.data.feature_columns),
        "excluded_features": list(config.data.excluded_features),
        "patient_independence_note": (
            "UCI processed.cleveland.data does not include persistent patient identifiers. "
            "Exact duplicate predictor rows are grouped before splitting, but patient "
            "independence across non-identical rows remains unverified."
        ),
        "duplicate_audit": dataset.duplicate_audit,
        "overlap_checks": overlap_checks,
        "split_summary": split_summary,
        "records": records,
    }


def save_split_manifest(manifest: dict[str, Any], path: Path) -> str:
    """Persist split manifest JSON deterministically and return its SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    path.write_text(serialized, encoding="utf-8")
    return sha256_bytes(serialized.encode("utf-8"))


def apply_split_manifest(
    frame: pd.DataFrame,
    manifest: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Join a validated dataset with its versioned split manifest and return split DataFrames."""
    mapping = {rec["source_row_key"]: rec["split"] for rec in manifest["records"]}
    if set(mapping.keys()) != set(frame["source_row_key"].tolist()):
        raise ValueError("Dataset source_row_keys do not match split manifest records.")

    assigned = frame.copy()
    assigned["split"] = assigned["source_row_key"].map(mapping)
    check_split_overlap(assigned, split_col="split")

    return {
        split_name: assigned[assigned["split"] == split_name].reset_index(drop=True)
        for split_name in ("train", "val", "holdout")
    }
