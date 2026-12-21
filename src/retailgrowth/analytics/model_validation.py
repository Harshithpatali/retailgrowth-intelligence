"""Decision-focused validation for temporal repeat-purchase models.

All candidate models and baselines are evaluated on identical matured-label folds.
Outputs are descriptive diagnostics, not a claim of independent-fold inference.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "repeat_purchase_90d"
EXCLUDED = {TARGET, "future_revenue", "future_invoices", "cutoff_date", "horizon_end",
            "Customer ID", "monetary_revenue", "avg_order_value"}
CAPACITIES = (0.05, 0.10, 0.20)


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows, total = [], len(y)
    value = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if not mask.any():
            continue
        confidence, observed = float(p[mask].mean()), float(y[mask].mean())
        count = int(mask.sum())
        value += count / total * abs(confidence - observed)
        rows.append({"bin_lower": float(edges[i]), "bin_upper": float(edges[i + 1]),
                     "count": count, "mean_predicted": confidence, "observed_rate": observed})
    return float(value), rows


def _top_capacity(y: np.ndarray, p: np.ndarray) -> dict:
    result = {}
    prevalence = float(y.mean())
    for capacity in CAPACITIES:
        n = max(1, int(np.ceil(len(y) * capacity)))
        idx = np.argsort(-p, kind="stable")[:n]
        precision = float(y[idx].mean())
        result[f"top_{int(capacity * 100)}pct"] = {
            "selected_customers": n, "capacity_fraction": float(n / len(y)),
            "precision": precision, "recall": float(y[idx].sum() / max(1, y.sum())),
            "lift_over_prevalence": float(precision / prevalence) if prevalence else None,
            "captured_positive_customers": int(y[idx].sum()),
        }
    return result


def _score(
    y: np.ndarray,
    p: np.ndarray,
    reference_prevalence: float | None = None,
    probability_model: bool = True,
) -> dict:
    prevalence = float(y.mean())
    reference = prevalence if reference_prevalence is None else float(reference_prevalence)
    brier = float(brier_score_loss(y, p))
    baseline_brier = float(brier_score_loss(y, np.full(len(y), reference)))
    ap = float(average_precision_score(y, p))
    result = {
        "average_precision": ap,
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size > 1 else None,
        "test_prevalence": prevalence,
        "average_precision_lift_vs_prevalence": ap / prevalence if prevalence > 0 else None,
        "intervention_capacity": _top_capacity(y, p),
    }
    if probability_model:
        ece, curve = _ece(y, p)
        result.update({
            "brier_score": brier,
            "brier_prevalence_baseline": baseline_brier,
            "brier_reference_prevalence": reference,
            "brier_skill_vs_prevalence": 1.0 - brier / baseline_brier if baseline_brier > 0 else None,
            "ece_10_equal_width_bins": ece,
            "calibration_curve": curve,
            "calibration_status": "probability_model",
        })
    else:
        result["calibration_status"] = "ranking_heuristic_not_a_probability_model"
    return result


def _interval(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) < 2:
        bounds = None
    else:
        margin = float(student_t.ppf(.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr)))
        bounds = [mean - margin, mean + margin]
    return {"mean_difference": mean, "std_difference": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "origins": int(len(arr)), "descriptive_95pct_t_interval": bounds}


def _segment_key(frame: pd.DataFrame) -> pd.Series:
    if "recency_days" in frame:
        return pd.cut(frame.recency_days, [-np.inf, 30, 90, 180, np.inf],
                      labels=["0-30d", "31-90d", "91-180d", "180d+"], include_lowest=True).astype(str)
    return pd.Series("unavailable", index=frame.index)


def _model_factories() -> dict:
    models = {
        "logistic_regression": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=42)),
        "hist_gradient_boosting": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, l2_regularization=2,
                                           random_state=42)),
    }
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = lambda: make_pipeline(
            SimpleImputer(strategy="median"), LGBMClassifier(
                n_estimators=250, learning_rate=.04, num_leaves=15, reg_lambda=2,
                subsample=.85, subsample_freq=1, verbosity=-1, random_state=42))
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        def xgb_factory():
            return make_pipeline(SimpleImputer(strategy="median"), XGBClassifier(
                n_estimators=250, max_depth=3, learning_rate=.04, subsample=.85,
                colsample_bytree=.85, reg_lambda=2, eval_metric="logloss", n_jobs=2,
                random_state=42))
        models["xgboost"] = xgb_factory
    except Exception:
        pass
    return models


def build_model_validation_report(snapshot: pd.DataFrame, output_dir: Path) -> dict:
    """Fit candidates and create paired, calibration, baseline and segment diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = snapshot.copy()
    data["cutoff_date"] = pd.to_datetime(data["cutoff_date"])
    data["horizon_end"] = pd.to_datetime(data["horizon_end"])
    features = [c for c in data.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    if not features:
        raise ValueError("No eligible numeric model features found.")
    folds: list[dict] = []
    paired: dict[str, dict[str, list[float]]] = {}
    segment_rows: list[dict] = []
    country_rows: list[dict] = []

    for cutoff in sorted(data.cutoff_date.unique())[1:]:
        train = data.loc[data.horizon_end <= cutoff]
        test = data.loc[data.cutoff_date == cutoff]
        if len(train) < 30 or len(test) < 30 or train[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
            folds.append({"cutoff": str(cutoff), "status": "skipped_insufficient_or_single_class"})
            continue
        x_train, x_test = train[features], test[features]
        y_train = train[TARGET].astype(int).to_numpy()
        y_test = test[TARGET].astype(int).to_numpy()
        predictions: dict[str, np.ndarray] = {
            "prevalence_baseline": np.full(len(test), float(y_train.mean())),
        }
        if "recency_days" in test:
            # Monotone recency score mapped to [0, 1] using the training distribution.
            scale = max(1.0, float(train.recency_days.quantile(.95)))
            predictions["recency_baseline"] = np.clip(1.0 - test.recency_days.to_numpy() / scale, 0, 1)
        model_errors = {}
        for name, factory in _model_factories().items():
            try:
                model = factory()
                model.fit(x_train, y_train)
                predictions[name] = model.predict_proba(x_test)[:, 1]
            except Exception as exc:
                model_errors[name] = f"{type(exc).__name__}: {exc}"

        fold_metrics = {name: _score(y_test, prob, float(y_train.mean()),
                                      probability_model=(name != "recency_baseline"))
                        for name, prob in predictions.items()}
        # Paired differences compare every available model against every other
        # model/baseline on the exact same test customers in this temporal fold.
        available_names = sorted(fold_metrics)
        for name in available_names:
            for comparator in available_names:
                if name == comparator:
                    continue
                for metric_name in ("average_precision", "roc_auc", "brier_score"):
                    left = fold_metrics[name].get(metric_name)
                    right = fold_metrics[comparator].get(metric_name)
                    if left is None or right is None:
                        continue
                    key = f"{comparator}:{metric_name}"
                    paired.setdefault(name, {}).setdefault(key, [])
                    paired[name][key].append(left - right)
        # Segment and country summaries use each model's predictions on this same fold.
        segment = _segment_key(test)
        frequency = pd.cut(test["frequency_invoices"], [-np.inf, 1, 3, 10, np.inf],
                           labels=["1", "2-3", "4-10", "11+"], include_lowest=True).astype(str) \
            if "frequency_invoices" in test else pd.Series("unavailable", index=test.index)
        for model_name, prob in predictions.items():
            for kind, labels in (("recency", segment), ("frequency", frequency),
                                 ("country", test["country"].fillna("Unknown").astype(str)
                                  if "country" in test else pd.Series("Unknown", index=test.index))):
                for group in sorted(labels.unique()):
                    mask = (labels.to_numpy() == group)
                    if int(mask.sum()) < 30 or np.unique(y_test[mask]).size < 2:
                        continue
                    country_rows.append({"cutoff": str(cutoff), "model": model_name,
                                         "dimension": kind, "segment": str(group),
                                         "n": int(mask.sum()), "prevalence": float(y_test[mask].mean()),
                                         "average_precision": float(average_precision_score(y_test[mask], prob[mask])),
                                         "roc_auc": float(roc_auc_score(y_test[mask], prob[mask])),
                                         "brier_score": (float(brier_score_loss(y_test[mask], prob[mask]))
                                                         if model_name != "recency_baseline" else None)})
        folds.append({"cutoff": str(cutoff), "train_rows": len(train), "test_rows": len(test),
                      "test_prevalence": float(y_test.mean()), "metrics": fold_metrics,
                      "model_errors": model_errors})

    valid = [fold for fold in folds if fold.get("metrics")]
    if not valid:
        raise ValueError("No valid temporal folds were available for model validation.")
    names = sorted({name for fold in valid for name in fold["metrics"]})
    summary = {}
    for name in names:
        summary[name] = {}
        for metric in ("average_precision", "roc_auc", "brier_score", "brier_skill_vs_prevalence",
                       "average_precision_lift_vs_prevalence", "ece_10_equal_width_bins"):
            vals = [fold["metrics"][name][metric] for fold in valid
                    if name in fold["metrics"] and metric in fold["metrics"][name]
                    and fold["metrics"][name][metric] is not None]
            if vals:
                summary[name][metric] = {"mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "folds": len(vals)}
    paired_summary = {}
    for model, comparisons in paired.items():
        paired_summary[model] = {}
        for comparison, vals in comparisons.items():
            paired_summary[model][comparison] = _interval(vals)

    # Selection is intentionally conservative and deterministic. No model is promoted
    # unless it beats both baselines in mean AP and does not materially worsen Brier/ECE.
    candidates = [name for name in names if name not in {"prevalence_baseline", "recency_baseline"}]
    eligible = []
    for name in candidates:
        ap = summary[name].get("average_precision", {}).get("mean", -np.inf)
        brier = summary[name].get("brier_score", {}).get("mean", np.inf)
        ece = summary[name].get("ece_10_equal_width_bins", {}).get("mean", np.inf)
        base_ap = max((summary[b].get("average_precision", {}).get("mean", -np.inf)
                       for b in ("prevalence_baseline", "recency_baseline") if b in summary), default=-np.inf)
        base_brier = summary.get("prevalence_baseline", {}).get("brier_score", {}).get("mean", np.inf)
        if ap > base_ap and brier <= base_brier + .02 and ece <= .15:
            eligible.append(name)
    selection = ({"status": "eligible_for_review_not_automatic_promotion",
                  "selected_candidate": min(eligible, key=lambda n: (
                      summary[n]["brier_score"]["mean"], summary[n]["ece_10_equal_width_bins"]["mean"],
                      -summary[n]["average_precision"]["mean"])),
                  "eligible_candidates": eligible}
                 if eligible else {"status": "no_model_passed_gates", "selected_candidate": None,
                                   "eligible_candidates": []})
    result: dict[str, Any] = {
        "method": "paired rolling-origin evaluation with full 90-day label maturity",
        "feature_columns": features, "feature_exclusions": sorted(EXCLUDED),
        "folds": folds, "summary_across_origins": summary,
        "paired_average_precision_differences": paired_summary,
        "calibration": {"method": "10 equal-width probability bins; fold-level reliability tables in folds",
                        "ece_definition": "sum(bin_count / n * abs(mean_probability - observed_rate))"},
        "baselines": {"prevalence": "training-fold positive prevalence, constant probability",
                      "recency": "monotone 1 - recency / training p95(recency), clipped to [0,1]"},
        "segment_evaluation": country_rows,
        "intervention_capacity": {"fractions": list(CAPACITIES),
                                  "metrics": "precision, recall, lift over fold prevalence and captured positives; per fold"},
        "model_selection": {"rule": "candidate mean AP must exceed both baselines; mean Brier <= prevalence Brier + 0.02; mean ECE <= 0.15. Eligible candidates are ranked by Brier, ECE, then AP. Eligibility is not automatic promotion.",
                            **selection},
        "limitations": ["Temporal folds are few and dependent; t intervals are descriptive, not independent-sample guarantees.",
                        "ECE depends on binning and should be interpreted with reliability curves and Brier score.",
                        "Recency baseline is a simple ranking heuristic, not a trained probability model.",
                        "Country and segment metrics omit groups with fewer than 30 rows or a single target class.",
                        "No business intervention economics or true capacity has been supplied; 5%, 10% and 20% are sensitivity points."],
    }
    (output_dir / "model_validation.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    lines = ["# Temporal repeat-purchase model validation", "",
             "## Summary across temporal origins", "",
             "| Model | AP mean ± SD | ROC-AUC mean ± SD | Brier mean ± SD | ECE mean ± SD |",
             "|---|---:|---:|---:|---:|"]
    for name, metrics in summary.items():
        def fmt(key):
            item = metrics.get(key)
            return "n/a" if not item else f'{item["mean"]:.4f} ± {item["std"]:.4f}'
        lines.append(f"| {name} | {fmt('average_precision')} | {fmt('roc_auc')} | {fmt('brier_score')} | {fmt('ece_10_equal_width_bins')} |")
    lines += ["", "## Paired fold-level differences", "",
              "Positive AP/ROC-AUC differences favour the candidate; negative Brier differences favour the candidate.", "",
              "| Candidate | Baseline / metric | Mean difference | SD | Descriptive 95% t interval |",
              "|---|---|---:|---:|---:|"]
    for model, comparisons in paired_summary.items():
        for comparison, item in comparisons.items():
            interval = item["descriptive_95pct_t_interval"]
            bounds = "n/a" if interval is None else f"[{interval[0]:.4f}, {interval[1]:.4f}]"
            lines.append(f'| {model} | {comparison} | {item["mean_difference"]:.4f} | {item["std_difference"]:.4f} | {bounds} |')
    lines += ["", "## Model selection", "",
              f'- Status: **{selection["status"]}**',
              f'- Selected candidate: **{selection["selected_candidate"] or "None"}**',
              f'- Eligible candidates: {", ".join(selection["eligible_candidates"]) or "None"}',
              "", "Eligibility is a review gate, not deployment approval. Inspect fold-level calibration, intervention and segment metrics before promotion.",
              "", "## Interpretation notes", ""]
    lines.extend(f"- {item}" for item in result["limitations"])
    (output_dir / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
