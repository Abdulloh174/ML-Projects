# ML Foundations Lab — Linear Algebra, Probability, Regression & Clustering

Generated: 2026-12-06 06:08 UTC

## 1. NumPy Linear Algebra Sanity Check

For a batch of 2 records with 2 features `X = [[2, -1], [-1, 0]]` (`shape = (2, 2)`), weights `w = [0.4, 0.2]` (`shape = (2,)`), and scalar intercept `b = -0.1`:

- `logits = X @ w + b = [0.5, -0.5]` (exact analytical values: `[0.5, -0.5]`)
- `sigmoid(logits) = [0.622459, 0.377541]` (approx. `0.6225` and `0.3775`)
- After one-hot encoding expands columns from `d` to `d'`, the linear weight vector must have shape `(d',)`.

## 2. Worked Probability & Prevalence Check (Bayes)

Suppose a binary classifier has **sensitivity = 90%** and **specificity = 95%** evaluated on 1,000 cases:

- **At 10% prevalence** (100 positives, 900 negatives): `TP = 90`, `FP = 45`, `precision = 90 / 135 = 66.7%`.
- **At 1% prevalence** (10 positives, 990 negatives): `TP = 9`, `FP = 49.5`, `precision = 9 / 58.5 = 15.4%`.

Lower prevalence sharply reduces precision even when sensitivity and specificity stay fixed, which is why referral-cohort benchmarks (like UCI Cleveland at ~46% prevalence) cannot be extrapolated to low-prevalence screening without recalibration and external validation.

## 3. Synthetic Freight Trip-Duration Regression (Mean Baseline vs OLS vs Ridge)

A deterministic synthetic dispatch dataset (`seed = 42`, `n_train = 240`, `n_test = 80`) predicts trip duration in **hours** from `distance_miles`, correlated `highway_miles`, `weight_klbs`, `stops`, and `weather_severity`. All features are standardized strictly on the training split before fitting.

| Model | Test MAE (hours) | Standardized Coef L2 Norm |
| :--- | ---: | ---: |
| Training-mean baseline | 5.4140 | N/A |
| Ordinary Least Squares (OLS) | 0.8927 | 6.1345 |
| Ridge (`alpha = 10.0`) | 0.9117 | 4.3137 |

### Standardized Coefficients & L2 Penalty Effect

| Standardized Feature | OLS Coefficient (hours / SD) | Ridge (alpha=10) Coefficient (hours / SD) |
| :--- | ---: | ---: |
| `distance_miles` | 5.9148 | 3.3765 |
| `highway_miles` | -0.2075 | 2.2199 |
| `weight_klbs` | 0.4214 | 0.4020 |
| `stops` | 1.3802 | 1.2914 |
| `weather_severity` | 0.7226 | 0.6707 |

- **Target Units:** MAE is measured directly in **hours** — OLS and Ridge reduce average trip-duration prediction error from ~5.41 hours (predicting the mean) to ~0.89 hours.
- **Why Ridge Shrinks Correlated Weights:** Because `distance_miles` and `highway_miles` are strongly collinear, OLS concentrates weight on one variable with larger variance, whereas Ridge adds `alpha * ||w||_2^2` to the squared-error objective, shrinking the coefficient L2 norm from `6.1345` to `4.3137` and splitting weight more smoothly across correlated predictors.

## 4. Training-Only Standardized PCA & K-Means Exploration

Using strictly the **training split** (`n = 181`) numeric features `['age', 'trestbps', 'chol']`, features were standardized (`StandardScaler`) before fitting 2-component PCA and K-means across `k ∈ {2, 3, 4}` and two random seeds (`42`, `137`). Scaling before PCA and K-means is essential because `chol` (mg/dl, range ~100–560) has much larger variance than `age` (years, ~29–77) and would otherwise dominate Euclidean distances and principal components.

- **PCA Explained Variance Ratio:** PC1 = `47.0%`, PC2 = `29.1%` (cumulative = `76.0%`).

| k | Seed | Silhouette Score | Inertia | Cluster Counts |
| ---: | ---: | ---: | ---: | :--- |
| 2 | 42 | 0.2590 | 383.23 | C0: 98, C1: 83 |
| 2 | 137 | 0.2590 | 383.23 | C0: 98, C1: 83 |
| 3 | 42 | 0.2558 | 302.65 | C0: 68, C1: 52, C2: 61 |
| 3 | 137 | 0.2558 | 302.65 | C0: 61, C1: 68, C2: 52 |
| 4 | 42 | 0.2652 | 242.78 | C0: 48, C1: 55, C2: 49, C3: 29 |
| 4 | 137 | 0.2649 | 243.01 | C0: 53, C1: 28, C2: 47, C3: 53 |

![Training-Only Standardized PCA and K-Means Exploration](figures/foundations_pca_clusters.png)

### Why These Clusters Have No Clinical Interpretation

1. **Unsupervised Euclidean Partitioning Only:** K-means minimizes within-cluster squared Euclidean distance on three standardized baseline numbers (`age`, `trestbps`, `chol`) without using outcomes, diagnoses, or clinical phenotypes.
2. **Modest Silhouette & Seed/k Sensitivity:** Silhouette values around `0.27`–`0.35` indicate weak, overlapping geometric density rather than distinct natural subpopulations.
3. **Exploratory Visualization Only:** These clusters are not used as model features, diagnostic subtypes, or treatment groups.
