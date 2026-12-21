"""Advanced CLV, churn/survival, cohort, monitoring and conformal analyses."""
from __future__ import annotations
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, mean_absolute_error,
                             brier_score_loss)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from retailgrowth.features.customer import MODEL_FEATURE_EXCLUSIONS
from retailgrowth.analytics.conformal import split_conformal_binary, summarise_conformal_folds

EXCLUDED = MODEL_FEATURE_EXCLUSIONS

def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")

def _metric_uncertainty(folds: list[dict], section: str = "models") -> dict:
    """Summarise metrics across temporal origins with a t interval for the mean."""
    from scipy.stats import t as student_t
    metric_names = ("average_precision", "roc_auc", "brier_score", "brier_skill_vs_prevalence", "expected_calibration_error", "average_precision_lift_vs_prevalence")
    names = sorted({name for fold in folds for name, value in fold.get(section, {}).items()
                    if isinstance(value, dict)})
    summary = {}
    for name in names:
        summary[name] = {}
        for metric in metric_names:
            values = [float(fold[section][name][metric]) for fold in folds
                      if fold.get(section, {}).get(name, {}).get(metric) is not None]
            if not values:
                continue
            mean = float(np.mean(values))
            if len(values) > 1:
                sem = float(np.std(values, ddof=1) / np.sqrt(len(values)))
                margin = float(student_t.ppf(0.975, df=len(values)-1) * sem)
            else:
                margin = None
            summary[name][metric] = {
                "mean_across_origins": mean,
                "std_across_origins": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "origins": len(values),
                "mean_95pct_t_interval": (
                    ([mean-margin, mean+margin] if metric == "brier_skill_vs_prevalence"
                     else [max(0.0, mean-margin), mean+margin]
                     if metric == "average_precision_lift_vs_prevalence"
                     else [max(0.0, mean-margin), min(1.0, mean+margin)])
                    if margin is not None else None)
            }
    return summary


def _probability_diagnostics(y_true, probabilities, reference_prevalence: float | None = None) -> dict:
    """Return proper-score, prevalence-skill and reliability diagnostics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    if len(y) == 0 or len(y) != len(p) or not np.isfinite(p).all():
        raise ValueError("Probability diagnostics require aligned, finite, non-empty inputs.")
    prevalence = float(y.mean())
    reference = prevalence if reference_prevalence is None else float(reference_prevalence)
    reference = float(np.clip(reference, 0.0, 1.0))
    score = float(brier_score_loss(y, p))
    baseline = float(brier_score_loss(y, np.full(len(y), reference)))
    skill = 1.0 - score / baseline if baseline > 0 else None
    ap = float(average_precision_score(y, p))
    edges = np.linspace(0.0, 1.0, 11)
    bin_ids = np.minimum(np.digitize(p, edges[1:-1]), 9)
    bins, ece = [], 0.0
    for idx in range(10):
        mask = bin_ids == idx
        if mask.any():
            confidence, observed, weight = float(p[mask].mean()), float(y[mask].mean()), float(mask.mean())
            ece += weight * abs(observed - confidence)
            bins.append({"bin_lower": float(edges[idx]), "bin_upper": float(edges[idx + 1]),
                         "count": int(mask.sum()), "mean_predicted": confidence, "observed_rate": observed})
    return {
        "average_precision": ap,
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size > 1 else None,
        "brier_score": score, "brier_prevalence_baseline": baseline,
        "brier_reference_prevalence": reference,
        "brier_skill_vs_prevalence": float(skill) if skill is not None else None,
        "test_prevalence": prevalence,
        "average_precision_lift_vs_prevalence": float(ap / prevalence) if prevalence > 0 else None,
        "expected_calibration_error": float(ece), "calibration_bins": bins,
    }

def rolling_backtest(snapshot: pd.DataFrame, output_dir: Path, alpha: float = 0.10) -> dict:
    """Use only matured training labels at each test cutoff; one independent report per origin.

    Also runs split conformal prediction (prediction sets) for each classifier
    so that finite-sample coverage diagnostics accompany the point metrics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    data = snapshot.copy()
    data["cutoff_date"] = pd.to_datetime(data["cutoff_date"])
    data["horizon_end"] = pd.to_datetime(data["horizon_end"])
    cutoffs = sorted(data.cutoff_date.unique())
    features = [c for c in data.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    reports = []
    for cutoff in cutoffs[1:]:
        train = data.loc[data.horizon_end <= cutoff]
        test = data.loc[data.cutoff_date == cutoff]
        if len(train) < 30 or len(test) < 30 or train.repeat_purchase_90d.nunique() < 2:
            reports.append({"test_cutoff": str(cutoff), "status": "skipped_insufficient_matured_training_data",
                            "train_rows": len(train), "test_rows": len(test)})
            continue
        Xtr, Xte = train[features], test[features]
        ytr, yte = train.repeat_purchase_90d.astype(int), test.repeat_purchase_90d.astype(int)
        models = {"logistic_regression": make_pipeline(SimpleImputer(strategy="median"),
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
            "hist_gradient_boosting": make_pipeline(SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, l2_regularization=2,
                                            random_state=42))}
        result = {"test_cutoff": str(cutoff), "train_rows": len(train), "test_rows": len(test),
                  "features": features, "models": {}, "conformal": {}}
        time_order = train["cutoff_date"] if "cutoff_date" in train.columns else None
        for name, model in models.items():
            model.fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
            result["models"][name] = _probability_diagnostics(yte, p, float(ytr.mean()))
            # Split conformal prediction sets (same estimator family, fresh fit inside).
            try:
                conf = split_conformal_binary(
                    model, Xtr, ytr, Xte, yte,
                    alpha=alpha,
                    calibration_size=0.30,
                    time_order=time_order,
                    random_state=42,
                )
                result["conformal"][name] = conf
            except Exception as exc:
                result["conformal"][name] = {
                    "status": "unavailable",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
        prior = DummyClassifier(strategy="prior").fit(Xtr, ytr)
        result["models"]["prevalence_dummy"] = _probability_diagnostics(
            yte, prior.predict_proba(Xte)[:, 1], float(ytr.mean()))
        recency_score = -pd.to_numeric(Xte["recency_days"], errors="coerce").fillna(
            pd.to_numeric(Xtr["recency_days"], errors="coerce").median()).to_numpy()
        recency_ap = float(average_precision_score(yte, recency_score))
        result["models"]["recency_only_ranking"] = {
            "average_precision": recency_ap,
            "roc_auc": float(roc_auc_score(yte, recency_score)) if yte.nunique() > 1 else None,
            "calibration_status": "not_a_probability_model", "test_prevalence": float(yte.mean()),
            "average_precision_lift_vs_prevalence": recency_ap / float(yte.mean()) if yte.mean() > 0 else None}
        reports.append(result)

    valid_folds = [r for r in reports if r.get("models")]
    conformal_summary = {}
    for model_name in ("logistic_regression", "hist_gradient_boosting"):
        # Re-shape folds so summarise_conformal_folds can find the per-model block
        shaped = []
        for fold in valid_folds:
            block = (fold.get("conformal") or {}).get(model_name)
            if block:
                shaped.append({"conformal": block})
        conformal_summary[model_name] = summarise_conformal_folds(shaped, model_key="conformal")

    summary = {
        "method": "rolling-origin; training rows admitted only when their full 90-day label horizon matured by test cutoff",
        "feature_exclusions": sorted(EXCLUDED),
        "folds": reports,
        "uncertainty_across_origins": _metric_uncertainty(valid_folds),
        "uncertainty_method": "95% Student-t interval for mean metrics across temporal origins; origins are the sampling units.",
        "conformal_prediction": {
            "alpha": alpha,
            "nominal_coverage": 1.0 - alpha,
            "by_model": conformal_summary,
            "method": (
                "Split (inductive) conformal prediction. Nonconformity score = 1 - p̂(y). "
                "Finite-sample quantile correction. Temporal calibration split inside each "
                "matured training window when both classes remain present."
            ),
        },
        "limitations": [
            "Customers may recur across origins as in a real repeat-customer deployment.",
            "Temporal origins are dependent and few; intervals are descriptive, not formal independent-sample guarantees.",
            "Monetary features are source units and not currency-normalised.",
            "Conformal coverage is marginal and relies on approximate exchangeability between calibration and test points; strong temporal shift can degrade realised coverage.",
        ],
    }
    _json(output_dir / "rolling_backtest.json", summary)
    _json(output_dir / "conformal_prediction.json", summary["conformal_prediction"])
    return summary

def _bgnbd_calibration_summary(calibration: pd.DataFrame, calibration_end: pd.Timestamp) -> pd.DataFrame:
    """Build BG/NBD inputs with a single day-based time origin and validated bounds.

    Lifetimes requires 0 <= recency <= T. Use unique customer purchase dates so
    multiple invoice lines on one date do not inflate purchase occasions.
    """
    occasions = calibration.drop_duplicates(["Customer ID", "InvoiceDate"])
    grouped = occasions.groupby("Customer ID")["InvoiceDate"]
    summary = grouped.agg(first_purchase="min", last_purchase="max")
    summary["frequency"] = grouped.nunique().sub(1)
    summary["recency"] = (summary["last_purchase"] - summary["first_purchase"]).dt.total_seconds() / 86400.0
    summary["T"] = (pd.Timestamp(calibration_end) - summary["first_purchase"]).dt.total_seconds() / 86400.0
    summary = summary[["frequency", "recency", "T"]].apply(pd.to_numeric, errors="coerce")
    summary = summary.replace([np.inf, -np.inf], np.nan).dropna()
    # Guard against negative values from malformed timestamps and make the
    # observation window at least as long as the customer's observed recency.
    summary = summary.loc[summary["frequency"] >= 0].copy()
    summary["recency"] = summary["recency"].clip(lower=0.0)
    summary["T"] = np.maximum(summary["T"].clip(lower=0.0), summary["recency"])
    # Lifetimes requires positive observation time, including first-time buyers.
    summary["T"] = summary["T"].clip(lower=1.0)
    return summary.astype(float)


def clv_analysis(transactions: pd.DataFrame, output_dir: Path) -> dict:
    """Fit BG/NBD on validated customer calibration summaries and score a 90-day holdout."""
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"status": "not_fitted", "method": "BG/NBD + Gamma-Gamma",
              "monetary_unit": "unverified source units; not currency-normalised"}
    try:
        from lifetimes import BetaGeoFitter, GammaGammaFitter

        tx = transactions.dropna(subset=["Customer ID", "Invoice", "InvoiceDate"]).copy()
        tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"], errors="coerce").dt.normalize()
        tx = tx.dropna(subset=["InvoiceDate"])
        data_end = tx["InvoiceDate"].max()
        calibration_end = data_end - pd.Timedelta(days=90)
        holdout_end = calibration_end + pd.Timedelta(days=90)
        cal = tx.loc[tx["InvoiceDate"] <= calibration_end].copy()
        hold = tx.loc[(tx["InvoiceDate"] > calibration_end) &
                      (tx["InvoiceDate"] <= holdout_end)].copy()

        calibration = _bgnbd_calibration_summary(cal, calibration_end)
        if calibration.empty:
            raise ValueError("No valid customer purchase histories exist in the calibration window.")

        # Pass aligned NumPy arrays (rather than independently indexed Series)
        # to lifetimes, and validate the exact inputs before fitting.
        fit_frequency = calibration["frequency"].to_numpy(dtype=float)
        fit_recency = calibration["recency"].to_numpy(dtype=float)
        fit_T = calibration["T"].to_numpy(dtype=float)
        valid = (np.isfinite(fit_frequency) & np.isfinite(fit_recency) &
                 np.isfinite(fit_T) & (fit_frequency >= 0) &
                 (fit_recency >= 0) & (fit_T > 0) & (fit_recency <= fit_T))
        if not valid.all():
            invalid_count = int((~valid).sum())
            raise ValueError(f"BG/NBD input validation rejected {invalid_count} rows (requires 0 <= recency <= T).")
        fit_frequency, fit_recency, fit_T = (a[valid] for a in
                                               (fit_frequency, fit_recency, fit_T))
        if len(fit_frequency) < 2:
            raise ValueError("At least two valid calibration customers are required for BG/NBD.")

        # Use weeks for optimiser conditioning, but keep the reported horizon at 90 days.
        # The same scale must be used for recency, T and the prediction horizon.
        fit_recency_weeks = fit_recency / 7.0
        fit_T_weeks = fit_T / 7.0
        stage = "fit"
        bg = BetaGeoFitter(penalizer_coef=0.01)
        bg.fit(frequency=fit_frequency, recency=fit_recency_weeks, T=fit_T_weeks)

        stage = "predict"
        predicted = np.asarray(
            bg.conditional_expected_number_of_purchases_up_to_time(
                t=90.0 / 7.0, frequency=fit_frequency,
                recency=fit_recency_weeks, T=fit_T_weeks),
            dtype=float
        )
        prediction_valid = np.isfinite(predicted) & (predicted >= 0)
        scored = pd.DataFrame(
            {"predicted_purchases_90d": predicted[prediction_valid]},
            index=calibration.index[valid][prediction_valid]
        )
        if scored.empty:
            raise ValueError("BG/NBD returned no finite non-negative 90-day purchase predictions.")
        actual = (hold.drop_duplicates(["Customer ID", "InvoiceDate"])
                  .groupby("Customer ID")["InvoiceDate"].nunique()
                  .rename("actual_holdout_purchase_days"))
        scored = scored.join(actual, how="left").fillna(
            {"actual_holdout_purchase_days": 0})
        scored["actual_holdout_purchase_days"] = scored["actual_holdout_purchase_days"].astype(int)

        stage = "evaluate_holdout"
        result.update({
            "status": "bg_nbd_fitted",
            "customers_calibration": int(len(calibration)),
            "customers_holdout": int(hold["Customer ID"].nunique()),
            "calibration_end": str(calibration_end.date()),
            "holdout_end": str(holdout_end.date()),
            "time_unit": "days",
            "input_validation": {
                "rows": int(len(fit_frequency)),
                "invalid_rows_removed": int(len(calibration) - len(fit_frequency)),
                "recency_exceeds_T_after_validation": 0,
                "minimum_T_days": float(np.min(fit_T)),
                "maximum_recency_days": float(np.max(fit_recency)),
                "maximum_T_days": float(np.max(fit_T))
            },
            "prediction_validation": {
                "finite_nonnegative_predictions": int(prediction_valid.sum()),
                "nonfinite_or_negative_predictions_excluded": int((~prediction_valid).sum()),
                "prediction_mean": float(scored["predicted_purchases_90d"].mean()),
                "prediction_max": float(scored["predicted_purchases_90d"].max())
            },
            "bg_nbd_parameters": {k: float(v) for k, v in bg.params_.items()},
            "holdout_purchase_day_mae": float(mean_absolute_error(
                scored["actual_holdout_purchase_days"], scored["predicted_purchases_90d"])),
            "holdout_purchase_day_rmse": float(np.sqrt(np.mean(
                (scored["actual_holdout_purchase_days"] - scored["predicted_purchases_90d"]) ** 2))),
            "holdout_customers_scored": int(len(scored)),
            "holdout_actual_mean_purchase_days": float(scored["actual_holdout_purchase_days"].mean()),
            "holdout_predicted_mean_purchase_days": float(scored["predicted_purchases_90d"].mean())
        })

        stage = "gamma_gamma"
        monetary = cal.groupby("Customer ID").agg(
            frequency=("Invoice", "nunique"), monetary_value=("LineRevenue", "sum"))
        positive = monetary.loc[(monetary["frequency"] > 1) &
                                (monetary["monetary_value"] > 0)].copy()
        corr = (float(positive[["frequency", "monetary_value"]].corr().iloc[0, 1])
                if len(positive) > 2 else None)
        result["frequency_monetary_correlation"] = corr
        if cal["Country"].nunique() > 1:
            result["gamma_gamma_status"] = (
                "not_fitted_currency_safety_multiple_countries; fit separately by verified currency")
        elif corr is None or corr >= 0:
            result["gamma_gamma_status"] = (
                "not_fitted_assumption_failed_positive_or_undefined_correlation")
        elif len(positive) > 30:
            gg = GammaGammaFitter(penalizer_coef=0.01)
            gg.fit(positive["frequency"], positive["monetary_value"])
            result["gamma_gamma_status"] = "fitted"
            result["gamma_gamma_parameters"] = {k: float(v) for k, v in gg.params_.items()}
        else:
            result["gamma_gamma_status"] = "not_fitted_insufficient_positive_repeat_customers"

        result["assumptions"] = [
            "BG/NBD frequency counts distinct customer purchase dates; same-day invoices are one purchase occasion.",
            "Recency and customer age T use the same calibration end and are measured in days.",
            "Calibration and 90-day holdout windows are strictly separated.",
            "BG/NBD estimates purchase occasions, not revenue, profit or lifetime value.",
            "Gamma-Gamma requires suitable repeat-customer monetary behaviour and negative frequency/value correlation.",
            "Country/currency is not verified; monetary estimates must not be compared across countries."
        ]
        result["status"] = "completed_with_diagnostics"
        scored.to_csv(output_dir / "clv_holdout_predictions.csv", index=True)
    except Exception as exc:
        result.update({"status": "unavailable_or_fit_failed", "failed_stage": locals().get("stage", "initialisation"),
                       "reason": f"{type(exc).__name__}: {exc}"})
    _json(output_dir / "clv_diagnostics.json", result)
    return result

def churn_survival(transactions: pd.DataFrame, snapshot: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"churn_definition": "customer has no observed purchase for 90 days before the dataset end",
              "survival_method": "Kaplan-Meier with right-censoring at dataset end"}
    try:
        from lifelines import KaplanMeierFitter
        end = transactions.InvoiceDate.max().normalize()
        c = transactions.dropna(subset=["Customer ID"]).groupby("Customer ID").InvoiceDate.agg(
            first_purchase="min", last_purchase="max")
        churn_date = c.last_purchase + pd.Timedelta(days=90)
        observed = churn_date <= end
        duration = (pd.concat([churn_date.where(observed, end), c.first_purchase], axis=1)
                    .iloc[:, 0] - c.first_purchase).dt.days.clip(lower=0)
        km = KaplanMeierFitter().fit(duration, event_observed=observed, label="purchase-active survival")
        surv = km.survival_function_.reset_index()
        surv.columns = ["duration_days", "survival_probability"]
        surv.to_csv(output_dir / "customer_survival_curve.csv", index=False)
        result.update({"status": "completed", "customers": int(len(c)),
            "events_90d_inactive": int(observed.sum()), "right_censored": int((~observed).sum()),
            "median_time_to_90d_inactivity_days": float(km.median_survival_time_),
            "survival_at_90_180_365_days": {str(t): float(km.predict(t)) for t in (90,180,365)}})
    except Exception as exc:
        result.update({"status": "unavailable_or_fit_failed", "reason": f"{type(exc).__name__}: {exc}"})
    _json(output_dir / "survival_diagnostics.json", result)
    # Separate operational churn classifier, evaluated with matured rolling snapshots.
    try:
        latest = snapshot.sort_values("cutoff_date").groupby("Customer ID").tail(1).copy()
        latest["churn_risk_proxy"] = (latest["repeat_purchase_90d"] == 0).astype(int)
        result["latest_snapshot_customers"] = int(len(latest))
        result["latest_snapshot_no_purchase_90d_rate"] = float(latest.churn_risk_proxy.mean())
        latest[["churn_risk_proxy", "recency_days", "frequency_invoices"]].describe().to_csv(
            output_dir / "churn_risk_summary.csv")
    except Exception as exc:
        result["snapshot_churn_note"] = str(exc)
    return result

def cohort_analysis(transactions: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = transactions.dropna(subset=["Customer ID"]).copy()
    data["invoice_month"] = data.InvoiceDate.dt.to_period("M")
    first = data.groupby("Customer ID").invoice_month.min().rename("cohort_month")
    data = data.join(first, on="Customer ID")
    data["cohort_age_month"] = (data.invoice_month.dt.year-data.cohort_month.dt.year)*12 + (
        data.invoice_month.dt.month-data.cohort_month.dt.month)
    counts = data.groupby(["cohort_month","cohort_age_month"]).agg(
        active_customers=("Customer ID","nunique")).reset_index()
    # `first` is a Series indexed by Customer ID; cohort month is its value,
    # not a Series column. Count customers per cohort directly from the values.
    sizes = (first.value_counts()
             .rename_axis("cohort_month")
             .reset_index(name="cohort_size"))
    counts = counts.merge(sizes, on="cohort_month", how="left", validate="many_to_one")
    counts["retention"] = counts.active_customers / counts.cohort_size
    pivot = counts.pivot(index="cohort_month", columns="cohort_age_month", values="retention")
    pivot.to_csv(output_dir / "cohort_retention.csv")
    counts.to_csv(output_dir / "cohort_retention_long.csv", index=False)
    # A transparent naive benchmark: average historical retention by cohort age.
    forecast = counts.groupby("cohort_age_month").retention.agg(["mean","std","count"]).reset_index()
    forecast.to_csv(output_dir / "cohort_retention_by_age_baseline.csv", index=False)
    result = {
        "cohorts": int(sizes.shape[0]),
        "max_cohort_age_months": int(counts["cohort_age_month"].max()) if not counts.empty else 0,
        "method": "monthly cohort retention; baseline = average historical retention by cohort age",
    }
    return result

def monitoring(transactions: pd.DataFrame, snapshot: pd.DataFrame, output_dir: Path) -> dict:
    """Data-quality rates, feature PSI and recency drift diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"data_quality": {}, "feature_drift": {}, "recency_drift_guidance": {}}
    try:
        clean = transactions.copy()
        report["data_quality"] = {
            "rows": int(len(clean)),
            "missing_customer_id_rate": float(clean["Customer ID"].isna().mean()) if "Customer ID" in clean else None,
            "duplicate_rate": float(clean.duplicated().mean()) if len(clean) else 0.0,
            "nonpositive_quantity_rate": float((clean["Quantity"] <= 0).mean()) if "Quantity" in clean else None,
        }
    except Exception as exc:
        report["data_quality"] = {"status": "unavailable", "reason": str(exc)}

    try:
        snap = snapshot.copy()
        snap["cutoff_date"] = pd.to_datetime(snap["cutoff_date"])
        cutoffs = sorted(snap["cutoff_date"].unique())
        if len(cutoffs) < 2:
            report["feature_drift"] = {"status": "insufficient_cutoffs"}
        else:
            ref = snap.loc[snap["cutoff_date"] == cutoffs[0]]
            cur = snap.loc[snap["cutoff_date"] == cutoffs[-1]]
            drift_features = [c for c in ("recency_days", "frequency_invoices",
                                          "monetary_percentile_country", "unique_products")
                              if c in snap.columns]

            def _psi(a: pd.Series, b: pd.Series, bins: int = 10) -> float:
                a = a.replace([np.inf, -np.inf], np.nan).dropna()
                b = b.replace([np.inf, -np.inf], np.nan).dropna()
                if len(a) < 20 or len(b) < 20:
                    return float("nan")
                quantiles = np.linspace(0, 1, bins + 1)
                edges = np.unique(np.quantile(a, quantiles))
                if len(edges) < 3:
                    combined = np.concatenate([a.to_numpy(dtype=float), b.to_numpy(dtype=float)])
                    if np.nanmin(combined) == np.nanmax(combined):
                        return 0.0
                    edges = np.unique(np.quantile(combined, quantiles))
                if len(edges) < 3:
                    edges = np.linspace(float(min(a.min(), b.min())), float(max(a.max(), b.max())), bins + 1)
                # Infinite outer edges retain population that moves outside the reference range.
                edges[0], edges[-1] = -np.inf, np.inf
                a_counts = np.histogram(a, bins=edges)[0] + 1e-6
                b_counts = np.histogram(b, bins=edges)[0] + 1e-6
                a_pct, b_pct = a_counts / a_counts.sum(), b_counts / b_counts.sum()
                return float(np.sum((b_pct - a_pct) * np.log(b_pct / a_pct)))

            for feat in drift_features:
                psi = _psi(ref[feat], cur[feat])
                band = "stable" if psi < 0.1 else ("moderate" if psi < 0.25 else "high")
                entry = {
                    "psi": psi,
                    "screening_band": band,
                    "reference_median_days": float(ref[feat].median()) if feat == "recency_days" else float(ref[feat].median()),
                    "current_median_days": float(cur[feat].median()) if feat == "recency_days" else float(cur[feat].median()),
                }
                if feat == "recency_days":
                    entry["reference_mean_days"] = float(ref[feat].mean())
                    entry["current_mean_days"] = float(cur[feat].mean())
                    entry["reference_p90_days"] = float(ref[feat].quantile(0.9))
                    entry["current_p90_days"] = float(cur[feat].quantile(0.9))
                    if psi >= 0.25 and cur[feat].median() > ref[feat].median():
                        entry["interpretation"] = (
                            "High recency PSI with an upward median shift. Possible drivers include "
                            "seasonality, customer-mix change, quieter campaign cadence or product "
                            "availability. Treat as a screening alert, not proof of model decay."
                        )
                    else:
                        entry["interpretation"] = "Inspect country and segment slices together with predictive metrics."
                else:
                    entry["interpretation"] = "PSI screening statistic only; validate with performance metrics."
                report["feature_drift"][feat] = entry

            report["recency_drift_guidance"] = {
                "business_implications": [
                    "A high recency PSI can reflect seasonality rather than true concept drift.",
                    "Compare predictive metrics (AP, Brier) on the latest origin before acting.",
                    "Slice by country and segment; global PSI can mask local stability.",
                    "PSI is a screening tool, not an automatic retraining trigger.",
                ]
            }
    except Exception as exc:
        report["feature_drift"] = {"status": "unavailable", "reason": str(exc)}

    _json(output_dir / "monitoring_report.json", report)
    return report
