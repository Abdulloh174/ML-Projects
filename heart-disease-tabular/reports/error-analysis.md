# Error Analysis & Limitations — Holdout Evaluation

Generated: 2026-12-06 06:08 UTC
Model Version: `0.1.0` (`logistic_regression`, `raw`)
Holdout Support: `n = 61`, positives = `28` (45.9%)

## 1. Prespecified Age-Band Slices

Slices with fewer than 5 positive observations are explicitly flagged as too small for stable recall comparisons.

| Slice | Count | Positives | Predicted Pos | FN | FP | Recall | Precision | Stability Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| <50 | 15 | 5 | 5 | 2 | 2 | 0.600 | 0.600 | Sufficient positives (>=5) |
| 50-59 | 30 | 14 | 16 | 1 | 3 | 0.929 | 0.812 | Sufficient positives (>=5) |
| >=60 | 16 | 9 | 11 | 0 | 2 | 1.000 | 0.818 | Sufficient positives (>=5) |

## 2. Prespecified Recorded-Sex Slices (UCI Binary Coding)

| Slice | Count | Positives | Predicted Pos | FN | FP | Recall | Precision | Stability Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 (UCI female) | 21 | 5 | 7 | 0 | 2 | 1.000 | 0.714 | Sufficient positives (>=5) |
| 1 (UCI male) | 40 | 23 | 25 | 3 | 5 | 0.870 | 0.800 | Sufficient positives (>=5) |

## 3. Aggregate False Positive & False Negative Patterns

- **Frozen Operating Threshold:** `0.4669`
- **False Positives (`n = 7`):** mean score = `0.635`; `2` fall within +0.10 of the threshold; `6` have UCI `cp=4` (asymptomatic chest pain code).
- **False Negatives (`n = 3`):** mean score = `0.365`; `1` fall within −0.10 of the threshold; `2` have non-asymptomatic `cp` codes (1–3).
- **Aggregate Pattern:** Because the primary model intentionally excludes exercise stress test (`thalach`, `exang`, `oldpeak`, `slope`) and fluoroscopy/thallium workup (`ca`, `thal`) variables to preserve pre-reference feature timing, borderline cases rely heavily on `cp`, `sex`, `age`, and baseline vitals.

### Invented Inspection Examples (Synthetic — Not Real Patients)

| Invented Profile | Key Pre-Reference Inputs | Typical Failure Mechanism |
| :--- | :--- | :--- |
| Synthetic Borderline FP | `age=61, sex=1, cp=4, trestbps=150, chol=275, fbs=0, restecg=2` | High baseline risk markers (`cp=4`, elevated admission BP and LVH ECG) push score above threshold even when downstream angiography is negative. |
| Synthetic Borderline FN | `age=47, sex=0, cp=2, trestbps=122, chol=205, fbs=0, restecg=0` | Younger baseline profile with non-asymptomatic chest pain and normal resting ECG receives a low pre-reference score; angiographic narrowing is harder to detect without downstream stress testing. |

## 4. Limitations & Responsible Medical ML Disclosures

1. **Historical Single-Site Cohort:** Collected from Cleveland Clinic Foundation referrals in the 1980s (`n = 303` total, `n = 61` holdout). Referral prevalence (~46%) does not match general-population screening prevalence.
2. **Small Holdout & Wide Uncertainty:** Holdout metrics and subgroup counts have wide sampling variance; slices with `< 5` positives cannot support reliable subgroup recall comparisons.
3. **Restricted Pre-Reference Feature Set:** Excluding `ca`, `thal`, `thalach`, `exang`, `oldpeak`, and `slope` avoids downstream workup leakage at the cost of lower raw discrimination relative to full-workup UCI benchmarks.
4. **Unverified Patient Linkage:** `processed.cleveland.data` lacks persistent patient IDs. Exact 7-feature duplicate groups were isolated across splits, but repeat visits with slightly changed vitals cannot be ruled out.
5. **Coarse Sex Coding:** UCI encodes `sex` strictly as `0` / `1` without richer clinical or demographic context.
6. **No External Validation or Geographic Generalizability:** Clinical performance and applicability to Tashkent or modern healthcare populations are **completely unclaimed**.
7. **Research Demo Boundary:** The model and FastAPI service exist solely as a reproducible retrospective ML engineering benchmark using invented payloads. Scores have **no clinical or diagnostic use**.
