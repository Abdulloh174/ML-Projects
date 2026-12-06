"""Unit tests for UCI Cleveland parsing, schema validation, duplicate grouping, and splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from heart_disease_tabular.config import load_config
from heart_disease_tabular.data import (
    apply_split_manifest,
    build_split_manifest,
    load_cleveland_file,
    parse_cleveland_dataframe,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "configs" / "experiment.toml"


def _synthetic_raw_rows(n: int = 50, include_duplicates: bool = True) -> pd.DataFrame:
    """Create synthetic 14-column Cleveland-formatted DataFrame."""
    cfg = load_config(CONFIG_PATH).data
    rows: list[list[str]] = []
    for i in range(n):
        age = str(40 + (i % 35))
        sex = str(i % 2)
        cp = str((i % 4) + 1)
        trestbps = str(115 + (i % 40))
        chol = str(190 + (i % 90))
        fbs = str(i % 2)
        restecg = str(i % 3)
        # Downstream / excluded fields including '?' markers in ca and thal
        thalach = str(140 + (i % 30))
        exang = str(i % 2)
        oldpeak = "1.2"
        slope = "2"
        ca = "?" if i % 10 == 0 else "0"
        thal = "?" if i % 15 == 0 else "3"
        num = str(i % 5)  # 0..4
        rows.append(
            [
                age, sex, cp, trestbps, chol, fbs, restecg,
                thalach, exang, oldpeak, slope, ca, thal, num,
            ]
        )

    if include_duplicates:
        # Inject an exact 7-feature duplicate with a different downstream field & conflicting label
        dup_row = list(rows[0])
        dup_row[11] = "2"  # excluded ca differs
        dup_row[13] = "3" if rows[0][13] == "0" else "0"
        rows.append(dup_row)
        # Inject another exact duplicate with matching label
        rows.append(list(rows[1]))

    return pd.DataFrame(rows, columns=list(cfg.raw_columns))


def test_parse_maps_target_drops_excluded_and_parses_question_mark(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH).data
    raw_df = _synthetic_raw_rows(n=20, include_duplicates=False)
    # Inject a '?' missing value in a retained numeric column to verify parsing
    raw_df.loc[0, "chol"] = "?"
    csv_path = tmp_path / "synthetic.data"
    raw_df.to_csv(csv_path, index=False, header=False)

    parsed = load_cleveland_file(csv_path, cfg)

    assert len(parsed.frame) == 20
    assert pd.isna(parsed.frame.loc[0, "chol"])
    assert parsed.raw_missing_counts["ca"] == 2
    assert parsed.raw_missing_counts["thal"] == 2
    assert parsed.raw_missing_counts["chol"] == 1
    assert set(parsed.frame["target"].unique()) == {0, 1}
    # Verify num and all 6 excluded features are completely absent
    for forbidden in (*cfg.excluded_features, "num"):
        assert forbidden not in parsed.frame.columns


def test_parse_rejects_unknown_target() -> None:
    cfg = load_config(CONFIG_PATH).data
    raw_df = _synthetic_raw_rows(n=10, include_duplicates=False)
    raw_df.loc[3, "num"] = "9"

    with pytest.raises(ValueError, match="Unknown target code"):
        parse_cleveland_dataframe(raw_df, cfg)


def test_parse_rejects_unknown_uci_category() -> None:
    cfg = load_config(CONFIG_PATH).data
    raw_df = _synthetic_raw_rows(n=10, include_duplicates=False)
    raw_df.loc[2, "cp"] = "7"

    with pytest.raises(ValueError, match="unknown UCI category"):
        parse_cleveland_dataframe(raw_df, cfg)


def test_parse_rejects_implausible_numeric_value() -> None:
    cfg = load_config(CONFIG_PATH).data
    raw_df = _synthetic_raw_rows(n=10, include_duplicates=False)
    raw_df.loc[1, "trestbps"] = "-20"

    with pytest.raises(ValueError, match="outside plausible bounds"):
        parse_cleveland_dataframe(raw_df, cfg)


def test_split_manifest_keeps_duplicate_groups_together_and_is_reproducible() -> None:
    cfg = load_config(CONFIG_PATH)
    raw_df = _synthetic_raw_rows(n=60, include_duplicates=True)
    parsed = parse_cleveland_dataframe(raw_df, cfg.data, raw_sha256="fixture-sha")

    assert parsed.duplicate_audit["duplicate_group_count"] >= 2
    assert parsed.duplicate_audit["conflicting_label_group_count"] >= 1

    m1 = build_split_manifest(parsed, cfg)
    m2 = build_split_manifest(parsed, cfg)

    # Exact reproducibility (ignoring timestamp)
    assert m1["records"] == m2["records"]
    assert m1["overlap_checks"]["passed"] is True

    splits = apply_split_manifest(parsed.frame, m1)
    assert set(splits.keys()) == {"train", "val", "holdout"}
    assert sum(len(s) for s in splits.values()) == len(parsed.frame)

    # Ensure zero duplicate_group_id crosses any two partitions
    g_train = set(splits["train"]["duplicate_group_id"])
    g_val = set(splits["val"]["duplicate_group_id"])
    g_holdout = set(splits["holdout"]["duplicate_group_id"])
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_holdout)
    assert g_val.isdisjoint(g_holdout)
