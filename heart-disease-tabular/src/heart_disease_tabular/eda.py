"""Training-only EDA, data card generation, and Seaborn/Matplotlib visualizations."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from heart_disease_tabular.config import ExperimentConfig
from heart_disease_tabular.data import ParsedDataset

FEATURE_METADATA: list[dict[str, str]] = [
    {
        "name": "age",
        "role": "Included (numeric)",
        "units_coding": "Years (integer/float)",
        "timing": "Baseline demographic available prior to angiography.",
    },
    {
        "name": "sex",
        "role": "Included (categorical)",
        "units_coding": "0 = female, 1 = male (UCI binary coding)",
        "timing": "Baseline demographic recorded at intake.",
    },
    {
        "name": "cp",
        "role": "Included (categorical)",
        "units_coding": "1 = typical angina, 2 = atypical angina, 3 = non-anginal pain, 4 = asymptomatic",
        "timing": "Presenting symptom history prior to invasive testing.",
    },
    {
        "name": "trestbps",
        "role": "Included (numeric)",
        "units_coding": "mm Hg (resting blood pressure on admission)",
        "timing": "Admission vital sign before reference angiography.",
    },
    {
        "name": "chol",
        "role": "Included (numeric)",
        "units_coding": "mg/dl (serum cholesterol)",
        "timing": "Routine pre-reference blood chemistry.",
    },
    {
        "name": "fbs",
        "role": "Included (categorical)",
        "units_coding": "1 = fasting blood sugar > 120 mg/dl, 0 = otherwise",
        "timing": "Routine pre-reference blood chemistry.",
    },
    {
        "name": "restecg",
        "role": "Included (categorical)",
        "units_coding": "0 = normal, 1 = ST-T wave abnormality, 2 = LV hypertrophy (Estes)",
        "timing": "Resting baseline ECG prior to exercise or invasive workup.",
    },
    {
        "name": "thalach",
        "role": "Excluded",
        "units_coding": "Maximum heart rate achieved (bpm)",
        "timing": "Exercise stress test measurement; availability depends on downstream workup.",
    },
    {
        "name": "exang",
        "role": "Excluded",
        "units_coding": "Exercise-induced angina (1 = yes, 0 = no)",
        "timing": "Exercise stress test measurement; omitted from pre-reference primary model.",
    },
    {
        "name": "oldpeak",
        "role": "Excluded",
        "units_coding": "ST depression induced by exercise relative to rest",
        "timing": "Exercise stress test measurement; omitted from pre-reference primary model.",
    },
    {
        "name": "slope",
        "role": "Excluded",
        "units_coding": "Slope of peak exercise ST segment (1–3)",
        "timing": "Exercise stress test measurement; omitted from pre-reference primary model.",
    },
    {
        "name": "ca",
        "role": "Excluded",
        "units_coding": "Number of major vessels (0–3) colored by fluoroscopy",
        "timing": "Fluoroscopy imaging feature close to reference procedure; excluded for timing/leakage risk.",
    },
    {
        "name": "thal",
        "role": "Excluded",
        "units_coding": "Thallium stress test code (3 = normal, 6 = fixed defect, 7 = reversible defect)",
        "timing": "Specialized nuclear stress workup; availability depends on diagnostic referral.",
    },
    {
        "name": "num",
        "role": "Target only (never a feature)",
        "units_coding": "Angiographic disease status: 0 -> 0 (negative), 1–4 -> 1 (positive)",
        "timing": "Reference angiographic outcome (>50% diameter narrowing in any major vessel).",
    },
]


def write_data_card(
    dataset: ParsedDataset,
    manifest: dict[str, Any],
    config: ExperimentConfig,
    output_path: Path,
) -> None:
    """Write reports/data-card.md with full provenance, SHA-256, schema, and duplicate audit."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    dup = dataset.duplicate_audit

    schema_lines = [
        "| Column | Role | UCI Coding / Units | Prediction-Time Assumption |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for item in FEATURE_METADATA:
        schema_lines.append(
            f"| `{item['name']}` | {item['role']} | {item['units_coding']} | {item['timing']} |"
        )

    missing_lines = [
        "| Raw Column | Missing (`?`) Count in Full File | Retained in Primary Model? |",
        "| :--- | ---: | :--- |",
    ]
    retained = set(config.data.feature_columns)
    for col, cnt in dataset.raw_missing_counts.items():
        status = (
            "Target (`num` -> binary)"
            if col == config.data.target_column
            else ("Yes" if col in retained else "Excluded")
        )
        missing_lines.append(f"| `{col}` | {cnt} | {status} |")

    split_lines = [
        "| Partition | Rows | Share | Positives | Prevalence | Unique Feature Groups |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("train", "val", "holdout"):
        s = manifest["split_summary"][name]
        split_lines.append(
            f"| `{name}` | {s['rows']} | {s['fraction']:.1%} | {s['positives']} | "
            f"{s['prevalence']:.3f} | {s['unique_duplicate_groups']} |"
        )

    raw_dist_str = ", ".join(
        f"`{k}`: {v}" for k, v in dataset.raw_target_distribution.items()
    )

    content = f"""# Data Card — UCI Cleveland Heart Disease (`processed.cleveland.data`)

Generated: {generated}

## 1. Source & Provenance

- **Dataset:** UCI Machine Learning Repository — Heart Disease (Cleveland subset, `processed.cleveland.data`)
- **Landing Page:** {config.data.uci_landing_url}
- **Direct File URL:** {config.data.source_url}
- **License:** {config.data.license}
- **Citation:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- **Raw File SHA-256:** `{dataset.raw_sha256}`
- **Observed Records:** {dataset.raw_row_count} (UCI documented count: {config.data.expected_rows})
- **Intended Scope:** Retrospective tabular ML benchmark and local API demo using invented requests. **Not for clinical use.**

## 2. Prediction Target

- **Raw Target:** `num` (angiographic disease status; raw distribution: {raw_dist_str}).
- **Binary Label Definition:** `target = 1` when `num` ∈ {{1, 2, 3, 4}} (>50% diameter narrowing in at least one major vessel); `target = 0` when `num == 0`.
- **`num` Exclusion:** `num` is strictly removed from all training inputs, preprocessing transformers, and API request schemas.

## 3. Accepted Feature Schema & Timing Policy

Only 7 baseline / admission variables with documented availability before exercise stress testing, fluoroscopy, or angiography are retained in the primary model.

{chr(10).join(schema_lines)}

## 4. Missingness Inventory (`?` Markers in Raw File)

{chr(10).join(missing_lines)}

Notice that all raw missing markers in `processed.cleveland.data` occur in excluded downstream workup columns (`ca`: {dataset.raw_missing_counts.get('ca', 0)}, `thal`: {dataset.raw_missing_counts.get('thal', 0)}). Because retained predictors have 0 raw missing entries in this file, imputation paths are explicitly exercised in unit tests with injected missing values and permitted via nullable fields in the API schema.

## 5. Duplicate Audit & Patient Independence

- **Total Rows:** {dup['total_rows']}
- **Unique 7-Feature Vectors (`duplicate_group_id`):** {dup['unique_feature_groups']}
- **Duplicate Groups (>1 row):** {dup['duplicate_group_count']} ({dup['rows_in_duplicate_groups']} rows total)
- **Conflicting Label Groups:** {dup['conflicting_label_group_count']}
- **Handling Rule:** {dup['handling_rule']}
- **Patient Independence Caveat:** {manifest['patient_independence_note']}

## 6. Versioned Partition Summary (`reports/split-manifest.json`)

- **Seed:** `{manifest['seed']}`
- **Strategy:** {manifest['split_strategy']}
- **Overlap Verification Passed:** `{manifest['overlap_checks']['passed']}` (0 cross-split row keys, 0 cross-split duplicate groups)

{chr(10).join(split_lines)}
"""
    output_path.write_text(content, encoding="utf-8")


def run_training_eda(
    train_df: pd.DataFrame,
    dataset: ParsedDataset,
    config: ExperimentConfig,
    reports_dir: Path,
    clipping_sensitivity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate training-only EDA tables and figures in reports/eda.md and reports/figures/."""
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Numeric distributions figure (training partition only)
    numeric_cols = list(config.data.numeric_features)
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(13, 4))
    for ax, col in zip(axes, numeric_cols, strict=True):
        sns.histplot(
            data=train_df,
            x=col,
            hue="target",
            bins=15,
            kde=True,
            multiple="layer",
            alpha=0.45,
            ax=ax,
            palette={0: "#2b6cb0", 1: "#c53030"},
        )
        ax.set_title(f"Train `{col}` distribution (n={len(train_df)})")
        ax.set_ylabel("Count")
    fig.suptitle("Training-Only Numeric Feature Histograms by Target", fontsize=12, y=1.02)
    fig.tight_layout()
    num_fig_path = figures_dir / "eda_numeric_distributions.png"
    fig.savefig(num_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Categorical prevalence & raw missingness figure (training split categories + raw missingness)
    cat_cols = list(config.data.categorical_features)
    fig, axes = plt.subplots(1, len(cat_cols) + 1, figsize=(16, 4))
    for ax, col in zip(axes[:-1], cat_cols, strict=True):
        counts = (
            train_df.groupby([col, "target"], observed=False)
            .size()
            .reset_index(name="count")
        )
        counts[col] = counts[col].astype(int).astype(str)
        sns.barplot(
            data=counts,
            x=col,
            y="count",
            hue="target",
            ax=ax,
            palette={0: "#2b6cb0", 1: "#c53030"},
        )
        ax.set_title(f"Train `{col}` codes")
        ax.set_xlabel("UCI code")
        ax.set_ylabel("Rows")
        ax.legend(title="target", fontsize=8)

    # Last panel: raw missingness across all 14 columns (highlighting excluded ca & thal)
    miss_df = pd.DataFrame(
        {
            "column": list(dataset.raw_missing_counts.keys()),
            "missing": list(dataset.raw_missing_counts.values()),
        }
    )
    miss_nonzero = miss_df[miss_df["missing"] > 0]
    if len(miss_nonzero) > 0:
        sns.barplot(data=miss_nonzero, x="column", y="missing", ax=axes[-1], color="#dd6b20")
        axes[-1].set_title("Raw `?` counts\n(excluded cols only)")
        axes[-1].set_ylabel("Missing rows")
        axes[-1].set_xlabel("Excluded column")
    else:
        axes[-1].text(0.5, 0.5, "0 missing values", ha="center", va="center")
        axes[-1].set_title("Raw `?` counts")
    fig.suptitle(
        f"Training-Only Categorical Counts (n={len(train_df)}) & Raw Missingness Inventory",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    cat_fig_path = figures_dir / "eda_categories_and_missingness.png"
    fig.savefig(cat_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Compute training summary stats
    n_train = int(len(train_df))
    pos_train = int(train_df["target"].sum())
    prev_train = pos_train / n_train

    num_summary_rows = [
        "| Feature | Missing (Train) | Min | Q25 | Median | Mean | Q75 | Max | Plausible Bounds | Extremes Note |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    extremes_notes: dict[str, str] = {}
    for col in numeric_cols:
        s = train_df[col]
        q25, med, q75 = np.percentile(s.dropna(), [25, 50, 75])
        iqr = q75 - q25
        upper_fence = q75 + 1.5 * iqr
        n_high = int((s > upper_fence).sum())
        low_b, high_b = config.data.plausible_ranges[col]
        note = (
            f"{n_high} row(s) above Tukey upper fence ({upper_fence:.1f}); "
            "clinically plausible and retained"
            if n_high > 0
            else "All values within Tukey fences"
        )
        extremes_notes[col] = note
        num_summary_rows.append(
            f"| `{col}` | {int(s.isna().sum())} | {s.min():.1f} | {q25:.1f} | {med:.1f} | "
            f"{s.mean():.1f} | {q75:.1f} | {s.max():.1f} | [{low_b:.0f}, {high_b:.0f}] | {note} |"
        )

    cat_summary_rows = [
        "| Feature | Missing (Train) | Observed UCI Codes (Train Count / Pos Rate) | Valid UCI Codes |",
        "| :--- | ---: | :--- | :--- |",
    ]
    for col in cat_cols:
        parts = []
        for code in config.data.valid_categories[col]:
            sub = train_df[train_df[col] == float(code)]
            cnt = len(sub)
            rate = f"{sub['target'].mean():.2f}" if cnt > 0 else "N/A"
            parts.append(f"`{code}`: {cnt} ({rate})")
        cat_summary_rows.append(
            f"| `{col}` | {int(train_df[col].isna().sum())} | {', '.join(parts)} | "
            f"{list(config.data.valid_categories[col])} |"
        )

    clip_md = ""
    if clipping_sensitivity is not None:
        clip_md = (
            "\n## 5. Fold-Internal Quantile Clipping Sensitivity Check\n\n"
            "Extreme numeric observations (such as high serum cholesterol or resting blood pressure) "
            "are physiologically plausible and **retained** in the primary pipeline. To check sensitivity "
            "without leakage, 1st–99th percentile clipping bounds were learned strictly inside each "
            "training CV fold for Logistic Regression:\n\n"
            f"- Unclipped Logistic Regression CV AP: **{clipping_sensitivity['unclipped_cv_ap_mean']:.4f} ± {clipping_sensitivity['unclipped_cv_ap_sd']:.4f}**\n"
            f"- Fold-clipped (1%–99%) Logistic Regression CV AP: **{clipping_sensitivity['clipped_cv_ap_mean']:.4f} ± {clipping_sensitivity['clipped_cv_ap_sd']:.4f}**\n"
            f"- Decision: {clipping_sensitivity['decision']}\n"
        )

    eda_text = f"""# Training-Only Exploratory Data Analysis

> **Leakage Boundary:** Every statistic and distribution plot below is computed strictly on the **training partition** (`n = {n_train}`, positives = `{pos_train}`, prevalence = `{prev_train:.3f}`). Validation and holdout partitions were not inspected during EDA.

## 1. Class Balance (Training Split)

- Positive (`target = 1`, `num` in 1–4): **{pos_train} / {n_train} ({prev_train:.1%})**
- Negative (`target = 0`, `num == 0`): **{n_train - pos_train} / {n_train} ({1 - prev_train:.1%})**

The classes are near-balanced on the Cleveland cohort; no resampling or class reweighting is forced by default unless supported by training CV.

## 2. Numeric Features & Plausible Extremes (Training Split)

{chr(10).join(num_summary_rows)}

![Training-Only Numeric Feature Histograms](figures/eda_numeric_distributions.png)

## 3. Categorical Coding & Support (Training Split)

{chr(10).join(cat_summary_rows)}

![Training-Only Categorical Counts and Raw Missingness](figures/eda_categories_and_missingness.png)

## 4. Missingness Discussion (Retained vs Excluded Columns)

- **Retained 7 predictors (training split):** `0` missing entries across `age`, `trestbps`, `chol`, `sex`, `cp`, `fbs`, `restecg`.
- **Excluded raw columns (UCI full-file inventory):** `ca` has **{dataset.raw_missing_counts.get('ca', 0)}** `?` entries and `thal` has **{dataset.raw_missing_counts.get('thal', 0)}** `?` entries. Both are excluded from the primary model because they stem from fluoroscopy / thallium stress workup rather than pre-reference baseline intake.
- **Imputation verification:** Because retained training predictors are complete, median numeric imputation and most-frequent categorical imputation are explicitly verified in `tests/test_pipeline.py` using injected missing values.
{clip_md}"""

    (reports_dir / "eda.md").write_text(eda_text, encoding="utf-8")

    return {
        "train_rows": n_train,
        "train_positives": pos_train,
        "train_prevalence": round(prev_train, 6),
        "figures": [str(num_fig_path), str(cat_fig_path)],
        "extremes_notes": extremes_notes,
    }
