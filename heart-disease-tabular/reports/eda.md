# Training-Only Exploratory Data Analysis

> **Leakage Boundary:** Every statistic and distribution plot below is computed strictly on the **training partition** (`n = 181`, positives = `83`, prevalence = `0.459`). Validation and holdout partitions were not inspected during EDA.

## 1. Class Balance (Training Split)

- Positive (`target = 1`, `num` in 1–4): **83 / 181 (45.9%)**
- Negative (`target = 0`, `num == 0`): **98 / 181 (54.1%)**

The classes are near-balanced on the Cleveland cohort; no resampling or class reweighting is forced by default unless supported by training CV.

## 2. Numeric Features & Plausible Extremes (Training Split)

| Feature | Missing (Train) | Min | Q25 | Median | Mean | Q75 | Max | Plausible Bounds | Extremes Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `age` | 0 | 34.0 | 47.0 | 54.0 | 54.2 | 61.0 | 77.0 | [18, 120] | All values within Tukey fences |
| `trestbps` | 0 | 94.0 | 120.0 | 130.0 | 132.0 | 140.0 | 192.0 | [50, 300] | 7 row(s) above Tukey upper fence (170.0); clinically plausible and retained |
| `chol` | 0 | 126.0 | 207.0 | 240.0 | 241.8 | 270.0 | 407.0 | [50, 700] | 1 row(s) above Tukey upper fence (364.5); clinically plausible and retained |

![Training-Only Numeric Feature Histograms](figures/eda_numeric_distributions.png)

## 3. Categorical Coding & Support (Training Split)

| Feature | Missing (Train) | Observed UCI Codes (Train Count / Pos Rate) | Valid UCI Codes |
| :--- | ---: | :--- | :--- |
| `sex` | 0 | `0`: 55 (0.29), `1`: 126 (0.53) | [0, 1] |
| `cp` | 0 | `1`: 14 (0.36), `2`: 33 (0.21), `3`: 56 (0.23), `4`: 78 (0.74) | [1, 2, 3, 4] |
| `fbs` | 0 | `0`: 154 (0.45), `1`: 27 (0.48) | [0, 1] |
| `restecg` | 0 | `0`: 90 (0.38), `1`: 3 (0.67), `2`: 88 (0.53) | [0, 1, 2] |

![Training-Only Categorical Counts and Raw Missingness](figures/eda_categories_and_missingness.png)

## 4. Missingness Discussion (Retained vs Excluded Columns)

- **Retained 7 predictors (training split):** `0` missing entries across `age`, `trestbps`, `chol`, `sex`, `cp`, `fbs`, `restecg`.
- **Excluded raw columns (UCI full-file inventory):** `ca` has **4** `?` entries and `thal` has **2** `?` entries. Both are excluded from the primary model because they stem from fluoroscopy / thallium stress workup rather than pre-reference baseline intake.
- **Imputation verification:** Because retained training predictors are complete, median numeric imputation and most-frequent categorical imputation are explicitly verified in `tests/test_pipeline.py` using injected missing values.

## 5. Fold-Internal Quantile Clipping Sensitivity Check

Extreme numeric observations (such as high serum cholesterol or resting blood pressure) are physiologically plausible and **retained** in the primary pipeline. To check sensitivity without leakage, 1st–99th percentile clipping bounds were learned strictly inside each training CV fold for Logistic Regression:

- Unclipped Logistic Regression CV AP: **0.7824 ± 0.0880**
- Fold-clipped (1%–99%) Logistic Regression CV AP: **0.7830 ± 0.0979**
- Decision: Retained unclipped plausible extremes (fold-clipped CV AP difference was +0.0006, within fold noise).
