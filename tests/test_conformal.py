"""Tests for split conformal prediction utilities."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from retailgrowth.analytics.conformal import (
    split_conformal_binary,
    summarise_conformal_folds,
    _conformal_quantile,
)


def _synthetic_binary(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "recency_days": rng.integers(1, 365, size=n),
        "frequency_invoices": rng.integers(1, 20, size=n),
        "monetary_percentile_country": rng.random(n),
    })
    # Simple signal: higher frequency → more likely to repurchase
    logits = -1.5 + 0.25 * X["frequency_invoices"] - 0.01 * X["recency_days"]
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    return X, pd.Series(y)


def test_conformal_quantile_finite_sample_correction():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    q = _conformal_quantile(scores, alpha=0.1)
    # With n=10, level = ceil(11*0.9)/10 = ceil(9.9)/10 = 10/10 = 1.0
    assert q == 1.0


def test_split_conformal_achieves_near_nominal_coverage():
    X, y = _synthetic_binary(500)
    X_train, X_test = X.iloc[:350], X.iloc[350:]
    y_train, y_test = y.iloc[:350], y.iloc[350:]
    est = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=0),
    )
    result = split_conformal_binary(
        est, X_train, y_train, X_test, y_test,
        alpha=0.10, calibration_size=0.30, random_state=0,
    )
    assert result["status"] == "completed"
    assert 0.75 <= result["coverage"] <= 1.0  # generous bound for small synthetic set
    assert result["avg_set_size"] >= 1.0
    assert result["empty_rate"] < 0.2
    assert result["n_calibration"] >= 15


def test_split_conformal_temporal_split_runs():
    X, y = _synthetic_binary(300)
    time_order = pd.Series(pd.date_range("2020-01-01", periods=300, freq="D"))
    X_train, X_test = X.iloc[:220], X.iloc[220:]
    y_train, y_test = y.iloc[:220], y.iloc[220:]
    est = make_pipeline(
        SimpleImputer(strategy="median"),
        LogisticRegression(max_iter=1000, random_state=1),
    )
    result = split_conformal_binary(
        est, X_train, y_train, X_test, y_test,
        alpha=0.15,
        time_order=time_order.iloc[:220],
        random_state=1,
    )
    assert result["status"] == "completed"
    assert result["split"] in {"temporal", "stratified_random"}
    assert result["nominal_coverage"] == 0.85


def test_summarise_conformal_folds():
    folds = [
        {"conformal": {
            "status": "completed", "alpha": 0.1, "nominal_coverage": 0.9,
            "coverage": 0.91, "avg_set_size": 1.2, "singleton_rate": 0.8,
            "empty_rate": 0.0,
        }},
        {"conformal": {
            "status": "completed", "alpha": 0.1, "nominal_coverage": 0.9,
            "coverage": 0.88, "avg_set_size": 1.3, "singleton_rate": 0.75,
            "empty_rate": 0.01,
        }},
    ]
    summary = summarise_conformal_folds(folds)
    assert summary["status"] == "completed"
    assert summary["origins"] == 2
    assert abs(summary["coverage"]["mean_across_origins"] - 0.895) < 1e-6
