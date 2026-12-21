import json

import numpy as np
import pandas as pd

from retailgrowth.analytics.model_validation import (
    _ece,
    _interval,
    build_model_validation_report,
)


def test_ece_returns_weighted_error_and_nonempty_bins():
    value, curve = _ece(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]), bins=5)
    assert 0 <= value <= 1
    assert sum(row["count"] for row in curve) == 4
    assert value < .25


def test_interval_reports_descriptive_paired_uncertainty():
    result = _interval([.1, .2, .3, .4, .5])
    assert result["origins"] == 5
    assert result["descriptive_95pct_t_interval"][0] < result["mean_difference"]
    assert result["descriptive_95pct_t_interval"][1] > result["mean_difference"]


def test_validation_pipeline_writes_json_and_markdown(tmp_path):
    rng = np.random.default_rng(7)
    rows = []
    cutoffs = pd.to_datetime(["2021-01-01", "2021-04-01", "2021-07-01"])
    for fold, cutoff in enumerate(cutoffs):
        for i in range(100):
            recency = float(rng.integers(1, 240))
            frequency = int(rng.integers(1, 12))
            label = int((recency < 100 and frequency > 4) or rng.random() < .12)
            rows.append({
                "Customer ID": f"{fold}-{i}", "cutoff_date": cutoff,
                "horizon_end": cutoff + pd.Timedelta(days=90),
                "recency_days": recency, "frequency_invoices": frequency,
                "monetary_percentile_country": float(rng.random()),
                "country": "UK" if i % 2 else "Germany",
                "repeat_purchase_90d": label,
                "future_invoices": label, "future_revenue": float(label * 10),
            })
    snapshot = pd.DataFrame(rows)
    # Ensure the first fold is matured by the second cutoff.
    snapshot.loc[snapshot.cutoff_date == cutoffs[0], "horizon_end"] = cutoffs[1]
    report = build_model_validation_report(snapshot, tmp_path)

    assert len([f for f in report["folds"] if "metrics" in f]) == 2
    assert "prevalence_baseline" in report["summary_across_origins"]
    assert "brier_skill_vs_prevalence" in report["summary_across_origins"]["logistic_regression"]
    assert "recency_baseline" in report["summary_across_origins"]
    assert report["model_selection"]["status"] in {
        "eligible_for_review_not_automatic_promotion", "no_model_passed_gates"
    }
    assert (tmp_path / "model_validation.json").exists()
    assert (tmp_path / "model_comparison.md").exists()
    stored = json.loads((tmp_path / "model_validation.json").read_text())
    assert "paired_average_precision_differences" in stored
    assert "intervention_capacity" in stored
    assert stored["segment_evaluation"]
