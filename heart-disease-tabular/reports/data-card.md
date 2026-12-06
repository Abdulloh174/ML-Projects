# Data Card — UCI Cleveland Heart Disease (`processed.cleveland.data`)

Generated: 2026-12-06 06:08 UTC

## 1. Source & Provenance

- **Dataset:** UCI Machine Learning Repository — Heart Disease (Cleveland subset, `processed.cleveland.data`)
- **Landing Page:** https://archive.ics.uci.edu/dataset/45/heart+disease
- **Direct File URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
- **License:** CC BY 4.0
- **Citation:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- **Raw File SHA-256:** `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`
- **Observed Records:** 303 (UCI documented count: 303)
- **Intended Scope:** Retrospective tabular ML benchmark and local API demo using invented requests. **Not for clinical use.**

## 2. Prediction Target

- **Raw Target:** `num` (angiographic disease status; raw distribution: `0`: 164, `1`: 55, `2`: 36, `3`: 35, `4`: 13).
- **Binary Label Definition:** `target = 1` when `num` ∈ {1, 2, 3, 4} (>50% diameter narrowing in at least one major vessel); `target = 0` when `num == 0`.
- **`num` Exclusion:** `num` is strictly removed from all training inputs, preprocessing transformers, and API request schemas.

## 3. Accepted Feature Schema & Timing Policy

Only 7 baseline / admission variables with documented availability before exercise stress testing, fluoroscopy, or angiography are retained in the primary model.

| Column | Role | UCI Coding / Units | Prediction-Time Assumption |
| :--- | :--- | :--- | :--- |
| `age` | Included (numeric) | Years (integer/float) | Baseline demographic available prior to angiography. |
| `sex` | Included (categorical) | 0 = female, 1 = male (UCI binary coding) | Baseline demographic recorded at intake. |
| `cp` | Included (categorical) | 1 = typical angina, 2 = atypical angina, 3 = non-anginal pain, 4 = asymptomatic | Presenting symptom history prior to invasive testing. |
| `trestbps` | Included (numeric) | mm Hg (resting blood pressure on admission) | Admission vital sign before reference angiography. |
| `chol` | Included (numeric) | mg/dl (serum cholesterol) | Routine pre-reference blood chemistry. |
| `fbs` | Included (categorical) | 1 = fasting blood sugar > 120 mg/dl, 0 = otherwise | Routine pre-reference blood chemistry. |
| `restecg` | Included (categorical) | 0 = normal, 1 = ST-T wave abnormality, 2 = LV hypertrophy (Estes) | Resting baseline ECG prior to exercise or invasive workup. |
| `thalach` | Excluded | Maximum heart rate achieved (bpm) | Exercise stress test measurement; availability depends on downstream workup. |
| `exang` | Excluded | Exercise-induced angina (1 = yes, 0 = no) | Exercise stress test measurement; omitted from pre-reference primary model. |
| `oldpeak` | Excluded | ST depression induced by exercise relative to rest | Exercise stress test measurement; omitted from pre-reference primary model. |
| `slope` | Excluded | Slope of peak exercise ST segment (1–3) | Exercise stress test measurement; omitted from pre-reference primary model. |
| `ca` | Excluded | Number of major vessels (0–3) colored by fluoroscopy | Fluoroscopy imaging feature close to reference procedure; excluded for timing/leakage risk. |
| `thal` | Excluded | Thallium stress test code (3 = normal, 6 = fixed defect, 7 = reversible defect) | Specialized nuclear stress workup; availability depends on diagnostic referral. |
| `num` | Target only (never a feature) | Angiographic disease status: 0 -> 0 (negative), 1–4 -> 1 (positive) | Reference angiographic outcome (>50% diameter narrowing in any major vessel). |

## 4. Missingness Inventory (`?` Markers in Raw File)

| Raw Column | Missing (`?`) Count in Full File | Retained in Primary Model? |
| :--- | ---: | :--- |
| `age` | 0 | Yes |
| `sex` | 0 | Yes |
| `cp` | 0 | Yes |
| `trestbps` | 0 | Yes |
| `chol` | 0 | Yes |
| `fbs` | 0 | Yes |
| `restecg` | 0 | Yes |
| `thalach` | 0 | Excluded |
| `exang` | 0 | Excluded |
| `oldpeak` | 0 | Excluded |
| `slope` | 0 | Excluded |
| `ca` | 4 | Excluded |
| `thal` | 2 | Excluded |
| `num` | 0 | Target (`num` -> binary) |

Notice that all raw missing markers in `processed.cleveland.data` occur in excluded downstream workup columns (`ca`: 4, `thal`: 2). Because retained predictors have 0 raw missing entries in this file, imputation paths are explicitly exercised in unit tests with injected missing values and permitted via nullable fields in the API schema.

## 5. Duplicate Audit & Patient Independence

- **Total Rows:** 303
- **Unique 7-Feature Vectors (`duplicate_group_id`):** 303
- **Duplicate Groups (>1 row):** 0 (0 rows total)
- **Conflicting Label Groups:** 0
- **Handling Rule:** All rows sharing identical normalized 7-feature predictor vectors are assigned the same duplicate_group_id and kept together within a single partition and CV fold. No duplicate rows are silently dropped; any label conflict is reported transparently.
- **Patient Independence Caveat:** UCI processed.cleveland.data does not include persistent patient identifiers. Exact duplicate predictor rows are grouped before splitting, but patient independence across non-identical rows remains unverified.

## 6. Versioned Partition Summary (`reports/split-manifest.json`)

- **Seed:** `42`
- **Strategy:** StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) grouped by normalized 7-feature duplicate_group_id: fold 0 -> holdout (~20%), fold 1 -> val (~20%), folds 2-4 -> train (~60%).
- **Overlap Verification Passed:** `True` (0 cross-split row keys, 0 cross-split duplicate groups)

| Partition | Rows | Share | Positives | Prevalence | Unique Feature Groups |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | 181 | 59.7% | 83 | 0.459 | 181 |
| `val` | 61 | 20.1% | 28 | 0.459 | 61 |
| `holdout` | 61 | 20.1% | 28 | 0.459 | 61 |
