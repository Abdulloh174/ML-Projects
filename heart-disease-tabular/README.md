# Heart Disease Tabular ML (`heart-disease-tabular`)

**Status:** Completed (v`0.1.0` frozen holdout evaluation, tests, CI workflow, and local Docker demo verified).

A reproducible, leak-safe tabular classification benchmark and local FastAPI inference demo on the public **UCI Cleveland Heart Disease** dataset (`processed.cleveland.data`), using **only 7 baseline/admission variables** with documented availability before exercise stress testing, fluoroscopy, or reference angiography.

> **Research Demo Boundary:** This repository is a retrospective ML engineering benchmark trained on historical public de-identified records (`n = 303`, 1980s Cleveland Clinic cohort). API demos use **invented payloads only**. Model scores and demo threshold flags have **no clinical or diagnostic use**.

---

## Architecture & Pipeline Flow

```text
UCI processed.cleveland.data (SHA-256 pinned)
  -> parse & validate schema (7 pre-reference features; exclude workup/exercise cols & num)
  -> group identical 7-feature rows -> StratifiedGroupKFold 60/20/20 split manifest
  -> training-only EDA & figures
  -> 5-fold group-aware CV + bounded GridSearchCV (4 candidates, AP selection metric)
  -> nested training-only OOF calibration comparison (raw vs sigmoid)
  -> threshold selection on separate validation split (precision >= 0.70 floor)
  -> freeze SHA-256 signed model bundle -> single holdout evaluation
  -> typed HeartDiseasePredictor -> FastAPI -> local Docker Compose demo (:8101)
```

---

## Frozen Evaluation Results

- **Split Manifest SHA-256:** `1d2386eb9062868a584cee8b7684d0dd45e5a779fe5e68e82e4b40fdf2293af4`
- **Raw Data SHA-256:** `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`
- **Holdout Support:** `61` rows · `28` positives (`45.9%` prevalence)
- **Decision Rule Frozen:** `2026-12-06` (`logistic_regression`, `C = 0.2`, `raw` scores, `threshold = 0.466908`)

### Candidate Comparison (Identical 5-Fold Training CV & Single Holdout Evaluation)

| Candidate | Training CV AP (mean ± SD) | Holdout ROC-AUC | Holdout AP | Holdout Trapezoidal PR-AUC | Holdout Brier | Fit Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy prevalence | `0.4586 ± 0.0139` | `0.5000` | `0.4590` | `0.7295` | `0.2483` | `0.21 s` |
| **Logistic regression (selected, raw)** | **`0.7824 ± 0.0880`** | **`0.8885`** | **`0.8685`** | **`0.8663`** | **`0.1481`** | **`1.01 s`** |
| Random forest (`n=100, depth=3`) | `0.7661 ± 0.0930` | `0.9048` | `0.8952` | `0.8930` | `0.1549` | `12.21 s` |
| Histogram gradient boosting (`lr=0.03, leaves=7`) | `0.7446 ± 0.0657` | `0.8777` | `0.8221` | `0.8177` | `0.1422` | `3.03 s` |
| Logistic regression (sigmoid calibrated, OOF-rejected) | `0.7463` (OOF AP) | `0.8874` | `0.8681` | `0.8669` | `0.1446` | — |

*Why AP and Trapezoidal PR-AUC are labeled separately:* Average Precision sums precision weighted by recall steps, whereas trapezoidal PR-AUC linearly interpolates across points—notice how the constant dummy baseline yields `AP = 0.4590` (exact prevalence) while its trapezoidal PR-AUC is `0.7295`.

*Selection rationale:* Logistic Regression achieved the highest training CV AP (`0.7824 ± 0.0880`) and was retained per the predeclared simplicity rule (`random_forest` CV AP `0.7661` did not exceed Logistic Regression). On training-only nested OOF calibration, raw Logistic Regression had slightly better Brier (`0.1816`) than sigmoid calibration (`0.1820`), so raw scores were frozen before inspecting holdout.

### Operating Point (Frozen on Separate Validation Split, Evaluated Once on Holdout)

| Frozen Threshold | Validation Precision / Recall | Holdout Precision | Holdout Recall | 0.70 Floor Achieved on Holdout | Holdout TN / FP / FN / TP |
| ---: | :--- | ---: | ---: | :--- | :--- |
| `0.466908` | `0.7222 / 0.9286` (36 flagged) | `0.7812` | `0.8929` | **Yes** (`0.7812 >= 0.70`) | `26 / 7 / 3 / 25` |

---

## Generated Reports & Evidence

- **Data Provenance & Schema:** [`reports/data-card.md`](reports/data-card.md)
- **Versioned Split Manifest:** [`reports/split-manifest.json`](reports/split-manifest.json)
- **Training-Only EDA & Clipping Check:** [`reports/eda.md`](reports/eda.md)
- **Machine-Readable Metrics:** [`reports/metrics.json`](reports/metrics.json)
- **Holdout Slice Error Analysis & Limitations:** [`reports/error-analysis.md`](reports/error-analysis.md)
- **ML Foundations Lab (Linear Algebra, Bayes, Freight OLS/Ridge, Train-Only PCA/K-Means):** [`reports/foundations-lab.md`](reports/foundations-lab.md)
- **Docker API Smoke, Logs, 40-Request Latency & Optimization Trade-Off:** [`reports/api-smoke.md`](reports/api-smoke.md)
- **Figures:** [`roc_curve.png`](reports/figures/roc_curve.png) · [`pr_curve.png`](reports/figures/pr_curve.png) · [`calibration_curve.png`](reports/figures/calibration_curve.png) · [`confusion_matrix.png`](reports/figures/confusion_matrix.png) · [`eda_numeric_distributions.png`](reports/figures/eda_numeric_distributions.png) · [`eda_categories_and_missingness.png`](reports/figures/eda_categories_and_missingness.png) · [`foundations_pca_clusters.png`](reports/figures/foundations_pca_clusters.png)

---

## Quickstart & Reproducible Commands

### 1. Fresh Environment Setup (Python 3.12 + Poetry)

```bash
cd heart-disease-tabular
poetry install --no-interaction
```

### 2. Lint & Offline Test Suite (No Network or Real Dataset Required)

```bash
poetry run ruff check .
poetry run pytest -q
```

### 3. Reproduce Training, Frozen Evaluation & Foundations Lab

```bash
poetry run hdt-train
poetry run hdt-evaluate
poetry run hdt-foundations
```

- Raw data downloads into local ignored `data/raw/processed.cleveland.data`.
- Versioned SHA-256 verified bundles are written to local ignored `artifacts/0.1.0/`, `artifacts/current/`, and rollback bundle `artifacts/0.1.0-baseline/`.

### 4. Local API & Docker Compose Demo (`http://localhost:8101`)

Run directly with Poetry:

```bash
MODEL_BUNDLE_DIR=artifacts/current PORT=8101 poetry run hdt-serve
```

Or run the containerized non-root service from the repository root (`ML-Projects/`):

```bash
docker compose config
docker compose up --build --wait
curl --fail-with-body http://localhost:8101/health
curl --fail-with-body -H "Content-Type: application/json" \
  --data-binary "@heart-disease-tabular/examples/predict.json" \
  http://localhost:8101/predict
curl -i -H "Content-Type: application/json" \
  --data-binary "@heart-disease-tabular/examples/predict_invalid.json" \
  http://localhost:8101/predict
docker compose down
```

---

## Responsible Medical ML & Limitations

- **Feature Timing Discipline:** Excludes `ca` (fluoroscopy), `thal` (nuclear stress), and exercise stress variables (`thalach`, `exang`, `oldpeak`, `slope`) because their availability depends on downstream workup. Keeps target `num` strictly out of all feature tables and API contracts.
- **Duplicate & Patient Leakage Controls:** Identical normalized 7-feature rows are grouped before splitting (`0` cross-split row keys or duplicate groups). Because `processed.cleveland.data` lacks persistent patient IDs, patient independence across non-identical rows remains unverified and is disclosed explicitly.
- **Threshold & Prevalence Caveat:** The `0.70` precision floor is an experimental portfolio operating rule evaluated on a ~46% referral cohort. Precision depends strongly on base prevalence; threshold behavior does not transfer to low-prevalence screening populations.
- **No Clinical or Regional Claims:** Small holdout (`n = 61`), coarse binary UCI sex coding, single historical 1980s site, and no external validation. Applicability to modern clinics or Tashkent populations is unclaimed.

---

## GCP Cloud Run Rollout & Rollback Design (Design Only)

Local execution uses Docker Compose; no cloud account or paid runtime is required for this portfolio demo. For a managed GCP deployment:

1. **Build & Immutable Digest:** After GitHub Actions CI passes, build the container image (bundling the verified `0.1.0` model artifact or mounting a version-pinned read-only volume), push to **Artifact Registry**, and record the immutable image digest (`@sha256:...`).
2. **Runtime Contract:** Deploy to **Cloud Run** listening on `0.0.0.0:${PORT}`, with a startup probe on `GET /health`, IAM-authenticated invocation, a dedicated least-privilege service account, and capped max instances/concurrency sized from the local benchmark (`p95 = 14.6 ms` single-worker CPU).
3. **Monitoring & Rollback:** Monitor request rate, p50/p95 latency, 4xx/5xx error counts, model revision tag, missing-field rates, and score-bucket drift in Cloud Logging/Monitoring (remembering quality degradation requires delayed ground-truth labels). Shift canary traffic gradually; on persistent latency/5xx spikes or validation anomalies, route 100% traffic back to the previous verified Cloud Run revision (or `0.1.0-baseline` artifact) and record both revision IDs, image digests, and rollback triggers.
