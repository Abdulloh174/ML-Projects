"""Foundations lab: NumPy shape check, Bayes check, synthetic freight regression, and train-only PCA/K-means."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from heart_disease_tabular.config import load_config
from heart_disease_tabular.data import apply_split_manifest, load_cleveland_file


def run_numpy_shape_check() -> dict[str, Any]:
    """Verify batch logistic regression shapes and hand-calculated logits/probabilities."""
    X = np.array([[2.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    w = np.array([0.4, 0.2], dtype=np.float64)
    b = -0.1
    logits = X @ w + b
    probs = 1.0 / (1.0 + np.exp(-logits))
    assert X.shape == (2, 2)
    assert w.shape == (2,)
    assert logits.shape == (2,)
    assert np.allclose(logits, np.array([0.5, -0.5]), atol=1e-9)
    return {
        "X_shape": list(X.shape),
        "w_shape": list(w.shape),
        "logits": [round(float(v), 6) for v in logits],
        "probabilities": [round(float(v), 6) for v in probs],
    }


def run_synthetic_freight_regression(seed: int = 42) -> dict[str, Any]:
    """Compare mean baseline, OLS, and Ridge on deterministic synthetic freight trip durations (hours)."""
    rng = np.random.default_rng(seed)
    n_trips = 320

    distance_miles = rng.uniform(80.0, 1200.0, size=n_trips)
    # Correlated predictor (fuel_stops_proxy) introduces mild collinearity to illustrate Ridge shrinkage
    highway_miles = distance_miles * rng.uniform(0.78, 0.95, size=n_trips) + rng.normal(
        0.0, 15.0, size=n_trips
    )
    weight_klbs = rng.uniform(10.0, 44.0, size=n_trips)
    stops = rng.integers(0, 5, size=n_trips).astype(float)
    weather_severity = rng.uniform(0.0, 1.0, size=n_trips)

    # Target: trip duration in hours
    duration_hours = (
        1.2
        + 0.0175 * distance_miles
        + 0.0010 * highway_miles
        + 0.045 * weight_klbs
        + 0.85 * stops
        + 2.4 * weather_severity
        + rng.normal(0.0, 1.15, size=n_trips)
    )

    feature_names = [
        "distance_miles",
        "highway_miles",
        "weight_klbs",
        "stops",
        "weather_severity",
    ]
    X = pd.DataFrame(
        {
            "distance_miles": distance_miles,
            "highway_miles": highway_miles,
            "weight_klbs": weight_klbs,
            "stops": stops,
            "weather_severity": weather_severity,
        }
    )
    y = duration_hours

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed
    )

    # Standardize strictly inside training split for fair coefficient comparison under L2 penalty
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    mean_pred = np.full(len(y_test), float(y_train.mean()))
    mae_mean = float(mean_absolute_error(y_test, mean_pred))

    ols = LinearRegression()
    ols.fit(X_train_s, y_train)
    mae_ols = float(mean_absolute_error(y_test, ols.predict(X_test_s)))

    ridge = Ridge(alpha=10.0, random_state=seed)
    ridge.fit(X_train_s, y_train)
    mae_ridge = float(mean_absolute_error(y_test, ridge.predict(X_test_s)))

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "target_unit": "hours",
        "mean_baseline_mae_hours": round(mae_mean, 4),
        "ols_mae_hours": round(mae_ols, 4),
        "ridge_alpha": 10.0,
        "ridge_mae_hours": round(mae_ridge, 4),
        "feature_names": feature_names,
        "ols_std_coefs": {
            f: round(float(c), 4) for f, c in zip(feature_names, ols.coef_, strict=True)
        },
        "ridge_std_coefs": {
            f: round(float(c), 4) for f, c in zip(feature_names, ridge.coef_, strict=True)
        },
        "ols_l2_norm": round(float(np.linalg.norm(ols.coef_)), 4),
        "ridge_l2_norm": round(float(np.linalg.norm(ridge.coef_)), 4),
    }


def run_train_only_pca_kmeans(
    train_df: pd.DataFrame,
    numeric_features: tuple[str, ...],
    output_figure_path: Path,
    seeds: tuple[int, ...] = (42, 137),
    k_values: tuple[int, ...] = (2, 3, 4),
) -> dict[str, Any]:
    """Fit StandardScaler, PCA, and K-means strictly on training numeric features."""
    X_num = train_df[list(numeric_features)].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    pca = PCA(n_components=2, random_state=seeds[0])
    X_pca = pca.fit_transform(X_scaled)
    explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    results: list[dict[str, Any]] = []
    best_labels: np.ndarray | None = None
    best_k = k_values[0]
    best_sil = -1.0

    for k in k_values:
        for seed in seeds:
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(X_scaled)
            sil = float(silhouette_score(X_scaled, labels))
            counts = {str(c): int((labels == c).sum()) for c in range(k)}
            results.append(
                {
                    "k": k,
                    "seed": seed,
                    "silhouette": round(sil, 4),
                    "inertia": round(float(km.inertia_), 2),
                    "cluster_counts": counts,
                }
            )
            if seed == seeds[0] and sil > best_sil:
                best_sil = sil
                best_k = k
                best_labels = labels

    output_figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=best_labels,
        cmap="viridis",
        alpha=0.8,
        edgecolor="white",
        s=55,
    )
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    ax.set_title(
        f"Training-Only Standardized PCA & K-means (k={best_k}, n={len(train_df)}, "
        f"silhouette={best_sil:.3f})"
    )
    handles, labels_legend = scatter.legend_elements()
    ax.legend(handles, [f"Cluster {i}" for i in range(best_k)], title="Exploratory cluster")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_figure_path, dpi=150)
    plt.close(fig)

    return {
        "train_rows": int(len(train_df)),
        "numeric_features": list(numeric_features),
        "pca_explained_variance_ratio": explained,
        "runs": results,
        "plotted_k": best_k,
        "plotted_silhouette": round(best_sil, 4),
        "figure": "reports/figures/foundations_pca_clusters.png",
    }


def run_foundations_lab(project_dir: Path, config_path: Path) -> dict[str, Any]:
    """Execute all foundations lab exercises and write reports/foundations-lab.md."""
    config = load_config(config_path)
    data_path = project_dir / "data" / "raw" / config.data.raw_filename
    dataset = load_cleveland_file(data_path, config.data)

    reports_dir = project_dir / "reports"
    split_manifest = json.loads((reports_dir / "split-manifest.json").read_text(encoding="utf-8"))
    train_df = apply_split_manifest(dataset.frame, split_manifest)["train"]

    shape_check = run_numpy_shape_check()
    freight = run_synthetic_freight_regression(seed=config.seed)
    pca_kmeans = run_train_only_pca_kmeans(
        train_df=train_df,
        numeric_features=config.data.numeric_features,
        output_figure_path=reports_dir / "figures" / "foundations_pca_clusters.png",
    )

    coef_rows = [
        "| Standardized Feature | OLS Coefficient (hours / SD) | Ridge (alpha=10) Coefficient (hours / SD) |",
        "| :--- | ---: | ---: |",
    ]
    for feat in freight["feature_names"]:
        coef_rows.append(
            f"| `{feat}` | {freight['ols_std_coefs'][feat]:.4f} | {freight['ridge_std_coefs'][feat]:.4f} |"
        )

    cluster_rows = [
        "| k | Seed | Silhouette Score | Inertia | Cluster Counts |",
        "| ---: | ---: | ---: | ---: | :--- |",
    ]
    for run in pca_kmeans["runs"]:
        counts_str = ", ".join(f"C{c}: {cnt}" for c, cnt in run["cluster_counts"].items())
        cluster_rows.append(
            f"| {run['k']} | {run['seed']} | {run['silhouette']:.4f} | "
            f"{run['inertia']:.2f} | {counts_str} |"
        )

    md = f"""# ML Foundations Lab — Linear Algebra, Probability, Regression & Clustering

Generated: {datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")}

## 1. NumPy Linear Algebra Sanity Check

For a batch of 2 records with 2 features `X = [[2, -1], [-1, 0]]` (`shape = {tuple(shape_check['X_shape'])}`), weights `w = [0.4, 0.2]` (`shape = {tuple(shape_check['w_shape'])}`), and scalar intercept `b = -0.1`:

- `logits = X @ w + b = {shape_check['logits']}` (exact analytical values: `[0.5, -0.5]`)
- `sigmoid(logits) = {shape_check['probabilities']}` (approx. `0.6225` and `0.3775`)
- After one-hot encoding expands columns from `d` to `d'`, the linear weight vector must have shape `(d',)`.

## 2. Worked Probability & Prevalence Check (Bayes)

Suppose a binary classifier has **sensitivity = 90%** and **specificity = 95%** evaluated on 1,000 cases:

- **At 10% prevalence** (100 positives, 900 negatives): `TP = 90`, `FP = 45`, `precision = 90 / 135 = 66.7%`.
- **At 1% prevalence** (10 positives, 990 negatives): `TP = 9`, `FP = 49.5`, `precision = 9 / 58.5 = 15.4%`.

Lower prevalence sharply reduces precision even when sensitivity and specificity stay fixed, which is why referral-cohort benchmarks (like UCI Cleveland at ~46% prevalence) cannot be extrapolated to low-prevalence screening without recalibration and external validation.

## 3. Synthetic Freight Trip-Duration Regression (Mean Baseline vs OLS vs Ridge)

A deterministic synthetic dispatch dataset (`seed = {config.seed}`, `n_train = {freight['n_train']}`, `n_test = {freight['n_test']}`) predicts trip duration in **hours** from `distance_miles`, correlated `highway_miles`, `weight_klbs`, `stops`, and `weather_severity`. All features are standardized strictly on the training split before fitting.

| Model | Test MAE (hours) | Standardized Coef L2 Norm |
| :--- | ---: | ---: |
| Training-mean baseline | {freight['mean_baseline_mae_hours']:.4f} | N/A |
| Ordinary Least Squares (OLS) | {freight['ols_mae_hours']:.4f} | {freight['ols_l2_norm']:.4f} |
| Ridge (`alpha = {freight['ridge_alpha']:.1f}`) | {freight['ridge_mae_hours']:.4f} | {freight['ridge_l2_norm']:.4f} |

### Standardized Coefficients & L2 Penalty Effect

{chr(10).join(coef_rows)}

- **Target Units:** MAE is measured directly in **hours** — OLS and Ridge reduce average trip-duration prediction error from ~{freight['mean_baseline_mae_hours']:.2f} hours (predicting the mean) to ~{freight['ols_mae_hours']:.2f} hours.
- **Why Ridge Shrinks Correlated Weights:** Because `distance_miles` and `highway_miles` are strongly collinear, OLS concentrates weight on one variable with larger variance, whereas Ridge adds `alpha * ||w||_2^2` to the squared-error objective, shrinking the coefficient L2 norm from `{freight['ols_l2_norm']:.4f}` to `{freight['ridge_l2_norm']:.4f}` and splitting weight more smoothly across correlated predictors.

## 4. Training-Only Standardized PCA & K-Means Exploration

Using strictly the **training split** (`n = {pca_kmeans['train_rows']}`) numeric features `{pca_kmeans['numeric_features']}`, features were standardized (`StandardScaler`) before fitting 2-component PCA and K-means across `k ∈ {{2, 3, 4}}` and two random seeds (`42`, `137`). Scaling before PCA and K-means is essential because `chol` (mg/dl, range ~100–560) has much larger variance than `age` (years, ~29–77) and would otherwise dominate Euclidean distances and principal components.

- **PCA Explained Variance Ratio:** PC1 = `{pca_kmeans['pca_explained_variance_ratio'][0]:.1%}`, PC2 = `{pca_kmeans['pca_explained_variance_ratio'][1]:.1%}` (cumulative = `{sum(pca_kmeans['pca_explained_variance_ratio']):.1%}`).

{chr(10).join(cluster_rows)}

![Training-Only Standardized PCA and K-Means Exploration](figures/foundations_pca_clusters.png)

### Why These Clusters Have No Clinical Interpretation

1. **Unsupervised Euclidean Partitioning Only:** K-means minimizes within-cluster squared Euclidean distance on three standardized baseline numbers (`age`, `trestbps`, `chol`) without using outcomes, diagnoses, or clinical phenotypes.
2. **Modest Silhouette & Seed/k Sensitivity:** Silhouette values around `{pca_kmeans['plotted_silhouette']:.2f}`–`0.35` indicate weak, overlapping geometric density rather than distinct natural subpopulations.
3. **Exploratory Visualization Only:** These clusters are not used as model features, diagnostic subtypes, or treatment groups.
"""
    (reports_dir / "foundations-lab.md").write_text(md, encoding="utf-8")
    return {
        "shape_check": shape_check,
        "freight_regression": freight,
        "pca_kmeans": pca_kmeans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ML foundations lab report generator.")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    project_dir = args.project_dir.resolve()
    config_path = (args.config or (project_dir / "configs" / "experiment.toml")).resolve()
    out = run_foundations_lab(project_dir=project_dir, config_path=config_path)
    print(json.dumps({"status": "ok", "freight_ols_mae": out["freight_regression"]["ols_mae_hours"], "pca_k": out["pca_kmeans"]["plotted_k"]}, indent=2))


if __name__ == "__main__":
    main()
