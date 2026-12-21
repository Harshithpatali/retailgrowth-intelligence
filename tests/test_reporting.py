from retailgrowth.reporting import write_results


def test_results_report_includes_current_and_decision_validation_metrics(tmp_path):
    rolling = {
        "folds": [{"models": {"logistic_regression": {}}}],
        "feature_exclusions": ["Customer ID"],
        "uncertainty_across_origins": {
            "logistic_regression": {
                "brier_skill_vs_prevalence": {
                    "mean_across_origins": 0.12,
                    "std_across_origins": 0.02,
                    "origins": 3,
                    "mean_95pct_t_interval": [0.05, 0.19],
                }
            }
        },
    }
    validation = {
        "folds": [{"metrics": {"logistic_regression": {}}}],
        "summary_across_origins": {
            "logistic_regression": {
                "brier_skill_vs_prevalence": {"mean": 0.15, "std": 0.01, "folds": 2}
            }
        },
    }
    path = write_results(
        tmp_path, {}, rolling, {"folds": []},
        {"status": "not_fitted"}, {"status": "completed"},
        {"cohorts": 2, "retention_definition": "monthly active share"},
        {"data_quality": {"rows": 100}}, model_validation=validation,
    )
    content = path.read_text(encoding="utf-8")
    assert "brier_skill_vs_prevalence" in content
    assert "0.1200" in content
    assert "Decision validation" in content
    assert "0.1500" in content
