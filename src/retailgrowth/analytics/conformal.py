"""Split conformal prediction for binary repeat-purchase classifiers.

Provides finite-sample, distribution-free marginal coverage guarantees for
prediction sets under exchangeability of the calibration and test points.

Method
------
Inductive (split) conformal prediction:

1. Fit the classifier on a proper training subset of the matured history.
2. Compute nonconformity scores on a held-out calibration subset:
       s_i = 1 - p̂(y_i | x_i)
3. Take the finite-sample corrected quantile
       q = Quantile( s_cal ; ceil((n_cal+1)(1-α)) / n_cal )
4. For a test point form the prediction set
       Γ(x) = { y ∈ {0,1} : 1 - p̂(y|x) ≤ q }

When the true label lies in Γ(x) with probability at least 1-α (under
exchangeability). Average set size measures efficiency.

Temporal note
-------------
Within each rolling origin the matured training window is split by cutoff
time so that calibration points are more recent than the pure fitting set.
This respects the temporal structure while still using only labels that have
fully matured by the test origin.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import train_test_split


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample (n+1) corrected conformal quantile."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set is empty.")
    # Level (1 - alpha) * (1 + 1/n)  →  index ceil((n+1)(1-alpha)) / n
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(1.0, level)
    return float(np.quantile(scores, level, method="higher"))


def split_conformal_binary(
    estimator: BaseEstimator,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    *,
    alpha: float = 0.10,
    calibration_size: float = 0.30,
    time_order: pd.Series | np.ndarray | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Inductive conformal prediction sets for a binary classifier.

    Parameters
    ----------
    estimator :
        Any sklearn-compatible classifier that implements fit / predict_proba.
    X_train, y_train :
        Matured training data available at the test origin.
    X_test, y_test :
        Prospective test fold.
    alpha :
        Miscoverage level (default 0.10 → nominal 90% coverage).
    calibration_size :
        Fraction of the matured training data reserved for calibration.
    time_order :
        Optional timestamps for the training rows. When supplied, the most
        recent fraction becomes the calibration set (temporal split).
    random_state :
        Used only for the random stratified fallback split.

    Returns
    -------
    dict with keys:
        alpha, quantile, coverage, avg_set_size, singleton_rate, empty_rate,
        coverage_class_0, coverage_class_1, n_fit, n_calibration, n_test,
        prediction_sets (list of lists), scores_calibration (summary stats).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    if not 0.05 <= calibration_size <= 0.5:
        raise ValueError("calibration_size should be between 0.05 and 0.5.")

    X_train = pd.DataFrame(X_train).reset_index(drop=True)
    y_train = pd.Series(np.asarray(y_train).astype(int)).reset_index(drop=True)
    X_test = pd.DataFrame(X_test).reset_index(drop=True)
    y_test = np.asarray(y_test).astype(int)

    if len(X_train) < 40 or y_train.nunique() < 2:
        return {
            "status": "skipped_insufficient_data",
            "alpha": alpha,
            "n_train": int(len(X_train)),
        }

    # --- split matured train into fit + calibration ----------------------------
    if time_order is not None:
        order = pd.Series(time_order).reset_index(drop=True)
        # Most recent calibration_size fraction becomes calibration.
        ranked = order.rank(method="first")
        threshold = ranked.quantile(1.0 - calibration_size)
        cal_mask = ranked >= threshold
        # Ensure both classes appear in calibration when possible.
        if y_train[cal_mask].nunique() < 2 or y_train[~cal_mask].nunique() < 2:
            # Fall back to stratified random split.
            idx_fit, idx_cal = train_test_split(
                np.arange(len(X_train)),
                test_size=calibration_size,
                stratify=y_train,
                random_state=random_state,
            )
        else:
            idx_cal = np.where(cal_mask)[0]
            idx_fit = np.where(~cal_mask)[0]
    else:
        idx_fit, idx_cal = train_test_split(
            np.arange(len(X_train)),
            test_size=calibration_size,
            stratify=y_train,
            random_state=random_state,
        )

    if len(idx_fit) < 20 or len(idx_cal) < 15:
        return {
            "status": "skipped_insufficient_split",
            "alpha": alpha,
            "n_fit": int(len(idx_fit)),
            "n_calibration": int(len(idx_cal)),
        }

    X_fit, y_fit = X_train.iloc[idx_fit], y_train.iloc[idx_fit]
    X_cal, y_cal = X_train.iloc[idx_cal], y_train.iloc[idx_cal]

    model = clone(estimator)
    model.fit(X_fit, y_fit)

    # Nonconformity on calibration: 1 - predicted probability of the true class
    proba_cal = model.predict_proba(X_cal)
    # Map class indices safely
    classes = list(model.classes_)
    class_to_col = {c: i for i, c in enumerate(classes)}
    scores_cal = np.array(
        [1.0 - proba_cal[i, class_to_col[int(y)]] for i, y in enumerate(y_cal)],
        dtype=float,
    )
    q = _conformal_quantile(scores_cal, alpha)

    # Prediction sets on test
    proba_te = model.predict_proba(X_test)
    sets: list[list[int]] = []
    for i in range(len(X_test)):
        s = []
        for c in classes:
            score = 1.0 - proba_te[i, class_to_col[int(c)]]
            if score <= q:
                s.append(int(c))
        sets.append(s)

    # Coverage & efficiency diagnostics
    covered = np.array([int(y_test[i]) in sets[i] for i in range(len(y_test))], dtype=bool)
    set_sizes = np.array([len(s) for s in sets], dtype=int)

    def _class_coverage(cls: int) -> float | None:
        mask = y_test == cls
        if mask.sum() == 0:
            return None
        return float(covered[mask].mean())

    return {
        "status": "completed",
        "alpha": alpha,
        "nominal_coverage": 1.0 - alpha,
        "quantile": q,
        "coverage": float(covered.mean()),
        "avg_set_size": float(set_sizes.mean()),
        "singleton_rate": float((set_sizes == 1).mean()),
        "empty_rate": float((set_sizes == 0).mean()),
        "doubleton_rate": float((set_sizes == 2).mean()),
        "coverage_class_0": _class_coverage(0),
        "coverage_class_1": _class_coverage(1),
        "n_fit": int(len(idx_fit)),
        "n_calibration": int(len(idx_cal)),
        "n_test": int(len(X_test)),
        "calibration_score_mean": float(scores_cal.mean()),
        "calibration_score_std": float(scores_cal.std(ddof=1)) if len(scores_cal) > 1 else 0.0,
        "split": "temporal" if time_order is not None else "stratified_random",
    }


def summarise_conformal_folds(folds: list[dict], model_key: str = "conformal") -> dict[str, Any]:
    """Aggregate conformal diagnostics across temporal origins."""
    from scipy.stats import t as student_t

    records = []
    for fold in folds:
        conf = fold.get(model_key) or {}
        if conf.get("status") != "completed":
            continue
        records.append(conf)

    if not records:
        return {"status": "no_valid_folds", "origins": 0}

    def _mean_sd_interval(values: list[float]) -> dict[str, Any]:
        arr = np.asarray(values, dtype=float)
        mean = float(arr.mean())
        if len(arr) > 1:
            sd = float(arr.std(ddof=1))
            sem = sd / np.sqrt(len(arr))
            margin = float(student_t.ppf(0.975, df=len(arr) - 1) * sem)
            interval = [max(0.0, mean - margin), min(1.0, mean + margin)]
        else:
            sd = 0.0
            interval = None
        return {
            "mean_across_origins": mean,
            "std_across_origins": sd,
            "origins": len(arr),
            "mean_95pct_t_interval": interval,
        }

    return {
        "status": "completed",
        "origins": len(records),
        "alpha": records[0]["alpha"],
        "nominal_coverage": records[0]["nominal_coverage"],
        "coverage": _mean_sd_interval([r["coverage"] for r in records]),
        "avg_set_size": _mean_sd_interval([r["avg_set_size"] for r in records]),
        "singleton_rate": _mean_sd_interval([r["singleton_rate"] for r in records]),
        "empty_rate": _mean_sd_interval([r["empty_rate"] for r in records]),
        "method": (
            "Split (inductive) conformal prediction with nonconformity "
            "s = 1 - p̂(y). Finite-sample quantile correction (n+1). "
            "Temporal calibration split within each matured training window when possible."
        ),
        "assumptions": [
            "Exchangeability between calibration and test points (approximate under temporal shift).",
            "Coverage guarantee is marginal, not conditional on a specific customer or segment.",
            "Empty sets are possible when the model is highly uncertain relative to the quantile.",
            "Temporal dependence across origins means the cross-origin intervals are descriptive.",
        ],
    }
