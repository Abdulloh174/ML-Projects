"""Single frozen holdout evaluation, plots, slice error analysis, and metrics export."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from heart_disease_tabular.config import load_config, sha256_file
from heart_disease_tabular.data import apply_split_manifest, load_cleveland_file
from heart_disease_tabular.pipeline import compute_binary_metrics, compute_slice_metrics
from heart_disease_tabular.predictor import HeartDiseasePredictor, verify_bundle_integrity


def _plot_roc_curves(
    y_true: np.ndarray,
    candidate_scores: dict[str, np.ndarray],
    candidate_metrics: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, scores in candidate_scores.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = candidate_metrics[name]["roc_auc"]
        label = f"{name} (ROC-AUC={auc_val:.3f})" if auc_val is not None else name
        ax.plot(fpr, tpr, lw=2, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"Holdout ROC Curves (n={len(y_true)}, positives={int(y_true.sum())})")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_pr_curves(
    y_true: np.ndarray,
    candidate_scores: dict[str, np.ndarray],
    candidate_metrics: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    prevalence = float(y_true.mean())
    for name, scores in candidate_scores.items():
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap_val = candidate_metrics[name]["average_precision"]
        trap_val = candidate_metrics[name]["trapezoidal_pr_auc"]
        label = (
            f"{name} (AP={ap_val:.3f}, trap PR-AUC={trap_val:.3f})"
            if ap_val is not None and trap_val is not None
            else name
        )
        ax.plot(rec, prec, lw=2, label=label)
    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        lw=1,
        label=f"Prevalence baseline ({prevalence:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Holdout Precision–Recall Curves (n={len(y_true)}, positives={int(y_true.sum())})")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_calibration_curve(
    calibration_bins: list[dict[str, Any]],
    brier_score: float,
    variant_label: str,
    n_holdout: int,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    populated = [b for b in calibration_bins if b["count"] > 0]
    xs = [b["mean_predicted_score"] for b in populated]
    ys = [b["observed_positive_rate"] for b in populated]
    counts = [b["count"] for b in populated]

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Perfect calibration")
    ax.plot(xs, ys, marker="o", lw=2, color="#2b6cb0", label=f"{variant_label} (Brier={brier_score:.3f})")
    for x, y, cnt in zip(xs, ys, counts, strict=True):
        ax.annotate(
            f"n={cnt}",
            (x, y),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Mean Predicted Score")
    ax.set_ylabel("Observed Positive Rate")
    ax.set_title(f"Holdout Reliability Curve with Bin Counts (n={n_holdout})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(
    operating_point: dict[str, Any] | None,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    if operating_point is None:
        ax.text(
            0.5,
            0.5,
            "No frozen threshold qualified\nunder validation precision floor (0.70).\nAPI runs in score-only mode.",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.set_axis_off()
        ax.set_title("Holdout Confusion Matrix — Threshold Criterion Missed")
    else:
        cm = operating_point["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
            ax=ax,
        )
        thr = operating_point["threshold"]
        prec = operating_point["precision"]
        rec = operating_point["recall"]
        prec_s = f"{prec:.3f}" if prec is not None else "N/A"
        rec_s = f"{rec:.3f}" if rec is not None else "N/A"
        ax.set_title(
            f"Holdout Confusion Matrix @ thr={thr:.3f}\n"
            f"(Precision={prec_s}, Recall={rec_s})"
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Observed Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _format_opt(val: float | int | None, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def _write_error_analysis_report(
    holdout_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float | None,
    slices: dict[str, list[dict[str, Any]]],
    operating_point: dict[str, Any] | None,
    manifest: dict[str, Any],
    output_path: Path,
) -> None:
    """Write reports/error-analysis.md with prespecified slices, aggregate error patterns, and limitations."""
    work = holdout_df.copy()
    work["score"] = scores

    def build_slice_table(rows: list[dict[str, Any]]) -> str:
        lines = [
            "| Slice | Count | Positives | Predicted Pos | FN | FP | Recall | Precision | Stability Note |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for r in rows:
            lines.append(
                f"| {r['slice']} | {r['count']} | {r['positive_count']} | "
                f"{_format_opt(r['predicted_positive_count'])} | "
                f"{_format_opt(r['false_negatives'])} | {_format_opt(r['false_positives'])} | "
                f"{_format_opt(r['recall'])} | {_format_opt(r['precision'])} | "
                f"{r['recall_stability_note']} |"
            )
        return "\n".join(lines)

    # Aggregate false positive / false negative inspection (no raw patient identifiers)
    error_pattern_lines: list[str] = []
    if threshold is not None and operating_point is not None:
        preds = (scores >= threshold).astype(int)
        work["pred"] = preds
        fps = work[(work["pred"] == 1) & (work["target"] == 0)]
        fns = work[(work["pred"] == 0) & (work["target"] == 1)]
        borderline_fps = int(((fps["score"] - threshold).abs() <= 0.10).sum())
        borderline_fns = int(((fns["score"] - threshold).abs() <= 0.10).sum())

        fp_mean_score = f"{fps['score'].mean():.3f}" if len(fps) > 0 else "N/A"
        fn_mean_score = f"{fns['score'].mean():.3f}" if len(fns) > 0 else "N/A"
        fp_asymp_cp = int((fps["cp"] == 4.0).sum()) if len(fps) > 0 else 0
        fn_non_asymp_cp = int((fns["cp"] != 4.0).sum()) if len(fns) > 0 else 0

        error_pattern_lines.extend(
            [
                f"- **Frozen Operating Threshold:** `{threshold:.4f}`",
                f"- **False Positives (`n = {len(fps)}`):** mean score = `{fp_mean_score}`; "
                f"`{borderline_fps}` fall within +0.10 of the threshold; `{fp_asymp_cp}` have UCI `cp=4` (asymptomatic chest pain code).",
                f"- **False Negatives (`n = {len(fns)}`):** mean score = `{fn_mean_score}`; "
                f"`{borderline_fns}` fall within −0.10 of the threshold; `{fn_non_asymp_cp}` have non-asymptomatic `cp` codes (1–3).",
                "- **Aggregate Pattern:** Because the primary model intentionally excludes exercise stress test (`thalach`, `exang`, `oldpeak`, `slope`) and fluoroscopy/thallium workup (`ca`, `thal`) variables to preserve pre-reference feature timing, borderline cases rely heavily on `cp`, `sex`, `age`, and baseline vitals.",
            ]
        )
    else:
        error_pattern_lines.append(
            "- **Threshold Criterion Missed:** No validation threshold met the 0.70 precision floor, "
            "so operating-point confusion counts (FP/FN) are intentionally left as `N/A` and the "
            "service operates in score-only mode."
        )

    content = f"""# Error Analysis & Limitations — Holdout Evaluation

Generated: {datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")}
Model Version: `{manifest['model_version']}` (`{manifest['selected_model']}`, `{manifest['score_variant']}`)
Holdout Support: `n = {len(holdout_df)}`, positives = `{int(holdout_df['target'].sum())}` ({holdout_df['target'].mean():.1%})

## 1. Prespecified Age-Band Slices

Slices with fewer than 5 positive observations are explicitly flagged as too small for stable recall comparisons.

{build_slice_table(slices['age_band'])}

## 2. Prespecified Recorded-Sex Slices (UCI Binary Coding)

{build_slice_table(slices['recorded_sex'])}

## 3. Aggregate False Positive & False Negative Patterns

{chr(10).join(error_pattern_lines)}

### Invented Inspection Examples (Synthetic — Not Real Patients)

| Invented Profile | Key Pre-Reference Inputs | Typical Failure Mechanism |
| :--- | :--- | :--- |
| Synthetic Borderline FP | `age=61, sex=1, cp=4, trestbps=150, chol=275, fbs=0, restecg=2` | High baseline risk markers (`cp=4`, elevated admission BP and LVH ECG) push score above threshold even when downstream angiography is negative. |
| Synthetic Borderline FN | `age=47, sex=0, cp=2, trestbps=122, chol=205, fbs=0, restecg=0` | Younger baseline profile with non-asymptomatic chest pain and normal resting ECG receives a low pre-reference score; angiographic narrowing is harder to detect without downstream stress testing. |

## 4. Limitations & Responsible Medical ML Disclosures

1. **Historical Single-Site Cohort:** Collected from Cleveland Clinic Foundation referrals in the 1980s (`n = 303` total, `n = {len(holdout_df)}` holdout). Referral prevalence (~46%) does not match general-population screening prevalence.
2. **Small Holdout & Wide Uncertainty:** Holdout metrics and subgroup counts have wide sampling variance; slices with `< 5` positives cannot support reliable subgroup recall comparisons.
3. **Restricted Pre-Reference Feature Set:** Excluding `ca`, `thal`, `thalach`, `exang`, `oldpeak`, and `slope` avoids downstream workup leakage at the cost of lower raw discrimination relative to full-workup UCI benchmarks.
4. **Unverified Patient Linkage:** `processed.cleveland.data` lacks persistent patient IDs. Exact 7-feature duplicate groups were isolated across splits, but repeat visits with slightly changed vitals cannot be ruled out.
5. **Coarse Sex Coding:** UCI encodes `sex` strictly as `0` / `1` without richer clinical or demographic context.
6. **No External Validation or Geographic Generalizability:** Clinical performance and applicability to Tashkent or modern healthcare populations are **completely unclaimed**.
7. **Research Demo Boundary:** The model and FastAPI service exist solely as a reproducible retrospective ML engineering benchmark using invented payloads. Scores have **no clinical or diagnostic use**.
"""
    output_path.write_text(content, encoding="utf-8")


def run_evaluation(
    project_dir: Path,
    config_path: Path,
    bundle_dir: Path | None = None,
    raw_data_path: Path | None = None,
) -> dict[str, Any]:
    """Run single frozen holdout evaluation on the verified release candidate and all candidates."""
    config = load_config(config_path)
    resolved_bundle = (bundle_dir or (project_dir / "artifacts" / config.model_version)).resolve()

    # Verify bundle SHA-256 before loading any serialized joblib objects
    manifest = verify_bundle_integrity(resolved_bundle)
    predictor = HeartDiseasePredictor.from_bundle(resolved_bundle)

    candidates_path = resolved_bundle / manifest["candidates_filename"]
    expected_cand_sha = manifest["artifact_hashes"].get(manifest["candidates_filename"])
    if expected_cand_sha and sha256_file(candidates_path) != expected_cand_sha:
        raise RuntimeError("Candidates artifact SHA-256 mismatch.")
    candidates_blob = joblib.load(candidates_path)

    data_path = raw_data_path or (project_dir / "data" / "raw" / config.data.raw_filename)
    dataset = load_cleveland_file(data_path, config.data)

    reports_dir = project_dir / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    split_manifest_path = reports_dir / "split-manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if sha256_file(split_manifest_path) != manifest["split_manifest_sha256"]:
        raise RuntimeError("split-manifest.json hash changed since training!")

    splits = apply_split_manifest(dataset.frame, split_manifest)
    holdout_df = splits["holdout"]
    feature_cols = list(config.data.feature_columns)
    X_holdout = holdout_df[feature_cols]
    y_holdout = holdout_df["target"].to_numpy(dtype=int)

    # Evaluate all 4 predeclared candidates + calibrated selected variant once on holdout
    candidate_models: dict[str, Any] = dict(candidates_blob["candidates"])
    calibrated_label = f"{manifest['selected_model']}_sigmoid_calibrated"
    candidate_models[calibrated_label] = candidates_blob["calibrated_selected"]

    holdout_scores: dict[str, np.ndarray] = {}
    holdout_metrics: dict[str, dict[str, Any]] = {}
    for name, est in candidate_models.items():
        probs = np.asarray(est.predict_proba(X_holdout)[:, 1], dtype=float)
        holdout_scores[name] = probs
        holdout_metrics[name] = compute_binary_metrics(y_holdout, probs)
        if name in manifest["cv_summaries"]:
            holdout_metrics[name]["train_cv"] = manifest["cv_summaries"][name]

    # Evaluate the exact released predictor on holdout with the frozen threshold
    released_scores = predictor.predict_proba_frame(holdout_df)
    released_metrics = compute_binary_metrics(
        y_holdout,
        released_scores,
        threshold=predictor.threshold,
        precision_floor=config.threshold.precision_floor,
    )

    slices = compute_slice_metrics(holdout_df, released_scores, predictor.threshold)

    # Generate required holdout figures
    roc_fig = figures_dir / "roc_curve.png"
    pr_fig = figures_dir / "pr_curve.png"
    cal_fig = figures_dir / "calibration_curve.png"
    cm_fig = figures_dir / "confusion_matrix.png"

    _plot_roc_curves(y_holdout, holdout_scores, holdout_metrics, roc_fig)
    _plot_pr_curves(y_holdout, holdout_scores, holdout_metrics, pr_fig)
    _plot_calibration_curve(
        released_metrics["calibration_bins"],
        released_metrics["brier_score"],
        f"{manifest['selected_model']} ({manifest['score_variant']})",
        len(y_holdout),
        cal_fig,
    )
    _plot_confusion_matrix(released_metrics["operating_point"], cm_fig)

    # Write error-analysis.md
    _write_error_analysis_report(
        holdout_df=holdout_df,
        scores=released_scores,
        threshold=predictor.threshold,
        slices=slices,
        operating_point=released_metrics["operating_point"],
        manifest=manifest,
        output_path=reports_dir / "error-analysis.md",
    )

    # Assemble machine-readable reports/metrics.json
    holdout_row_keys_hash = sha256_file(split_manifest_path)
    metrics_payload: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "model_version": manifest["model_version"],
        "git_commit_sha": manifest["git_commit_sha"],
        "raw_data_sha256": manifest["raw_data_sha256"],
        "split_manifest_sha256": holdout_row_keys_hash,
        "config_sha256": manifest["config_sha256"],
        "selected_model": manifest["selected_model"],
        "selection_reason": manifest["selection_reason"],
        "score_variant": manifest["score_variant"],
        "calibration_oof_summary": manifest["calibration_summary"],
        "validation_threshold_decision": manifest["threshold_decision"],
        "clipping_sensitivity": manifest["clipping_sensitivity"],
        "holdout_summary": {
            "rows": int(len(y_holdout)),
            "positives": int(y_holdout.sum()),
            "negatives": int(len(y_holdout) - y_holdout.sum()),
            "prevalence": round(float(y_holdout.mean()), 6),
        },
        "released_model_holdout": released_metrics,
        "candidates_holdout": holdout_metrics,
        "holdout_slices": slices,
        "figures": {
            "roc_curve": "reports/figures/roc_curve.png",
            "pr_curve": "reports/figures/pr_curve.png",
            "calibration_curve": "reports/figures/calibration_curve.png",
            "confusion_matrix": "reports/figures/confusion_matrix.png",
        },
    }

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    # Update release_metrics inside bundle manifest and re-sign manifest.sha256
    manifest["release_metrics"] = {
        "holdout_roc_auc": released_metrics["roc_auc"],
        "holdout_average_precision": released_metrics["average_precision"],
        "holdout_trapezoidal_pr_auc": released_metrics["trapezoidal_pr_auc"],
        "holdout_brier_score": released_metrics["brier_score"],
        "operating_point": released_metrics["operating_point"],
    }
    manifest_path = resolved_bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    new_sha = sha256_file(manifest_path)
    (resolved_bundle / "manifest.sha256").write_text(
        f"{new_sha}  manifest.json\n", encoding="utf-8"
    )

    # Keep artifacts/current synchronized with the evaluated bundle
    current_dir = project_dir / "artifacts" / "current"
    if resolved_bundle != current_dir:
        if current_dir.exists():
            shutil.rmtree(current_dir)
        shutil.copytree(resolved_bundle, current_dir)

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen heart-disease-tabular bundle.")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--raw-data", type=Path, default=None)
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    config_path = (args.config or (project_dir / "configs" / "experiment.toml")).resolve()
    result = run_evaluation(
        project_dir=project_dir,
        config_path=config_path,
        bundle_dir=args.bundle_dir.resolve() if args.bundle_dir else None,
        raw_data_path=args.raw_data.resolve() if args.raw_data else None,
    )
    print(
        json.dumps(
            {
                "status": "evaluated",
                "model_version": result["model_version"],
                "holdout_roc_auc": result["released_model_holdout"]["roc_auc"],
                "holdout_ap": result["released_model_holdout"]["average_precision"],
                "holdout_trapezoidal_pr_auc": result["released_model_holdout"][
                    "trapezoidal_pr_auc"
                ],
                "holdout_brier": result["released_model_holdout"]["brier_score"],
                "operating_point": result["released_model_holdout"]["operating_point"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
