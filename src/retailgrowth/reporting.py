"""Deterministic Markdown summary generated from pipeline result JSON objects."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _metric_rows(report: dict, label: str) -> list[str]:
    summary = report.get("uncertainty_across_origins") or report.get("summary_across_origins", {})
    rows = []
    for model, metrics in sorted(summary.items()):
        for metric, values in sorted(metrics.items()):
            interval = values.get("mean_95pct_t_interval")
            interval_text = f"[{_fmt(interval[0])}, {_fmt(interval[1])}]" if interval else "n/a"
            mean = values.get("mean_across_origins", values.get("mean"))
            std = values.get("std_across_origins", values.get("std"))
            origins = values.get("origins", values.get("folds", "n/a"))
            rows.append(
                f"| {label} | {model} | {metric} | {_fmt(mean)} "
                f"| {_fmt(std)} | {origins} | {interval_text} |"
            )
    return rows


def write_results(
    output_dir: Path,
    evaluation: dict,
    rolling: dict,
    boosted: dict,
    clv: dict,
    survival: dict,
    cohorts: dict,
    monitoring: dict,
    model_validation: dict | None = None,
) -> Path:
    """Write reports/RESULTS.md using only metrics produced by the current run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = (_metric_rows(rolling, "Rolling models")
            + _metric_rows(boosted, "Boosted models")
            + _metric_rows(model_validation or {}, "Decision validation"))
    lines = [
        "# Latest pipeline results",
        "",
        "> Generated from the current pipeline execution. Values are not copied from historical notebook outputs.",
        "",
        "## Temporal model metrics",
        "",
        "| Evaluation | Model | Metric | Mean | SD | Origins | 95% t interval |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    lines.extend(rows or ["| n/a | n/a | n/a | n/a | n/a | 0 | n/a |"])
    lines.extend([
        "",
        "The interval is descriptive across temporal origins. Origins can be dependent and are not independent customer samples.",
        "",
        "## Evaluation coverage",
        "",
        f"- Rolling origins: {sum(bool(f.get('models')) for f in rolling.get('folds', []))}",
        f"- Boosted origins: {sum(bool(f.get('models')) for f in boosted.get('folds', []))}",
        f"- Decision-validation origins: {sum(bool(f.get('metrics')) for f in (model_validation or {}).get('folds', []))}",
        f"- Feature exclusions: {', '.join(rolling.get('feature_exclusions', [])) or 'not reported'}",
        "",
        "## CLV diagnostics",
        "",
        f"- Status: {clv.get('status', 'not reported')}",
        f"- Holdout purchase-day MAE: {_fmt(clv.get('holdout_purchase_day_mae'))}",
        f"- Holdout purchase-day RMSE: {_fmt(clv.get('holdout_purchase_day_rmse'))}",
        f"- Gamma-Gamma: {clv.get('gamma_gamma_status', 'not reported')}",
        "",
        "## Survival and cohorts",
        "",
        f"- Survival status: {survival.get('status', 'not reported')}",
        f"- Cohorts: {_fmt(cohorts.get('cohorts'))}",
        f"- Cohort retention definition: {cohorts.get('retention_definition', 'not reported')}",
        "",
        "## Monitoring",
        "",
        f"- Monitored rows: {_fmt(monitoring.get('data_quality', {}).get('rows'))}",
        f"- Missing customer ID rate: {_fmt(monitoring.get('data_quality', {}).get('missing_customer_id_rate'))}",
        f"- Duplicate rate: {_fmt(monitoring.get('data_quality', {}).get('duplicate_rate'))}",
        "",
        "## Interpretation safeguards",
        "",
        "- Brier skill is relative to the training-fold prevalence probability baseline; positive values indicate lower Brier loss than that baseline.",
        "- Average-precision lift uses test-fold prevalence as the no-skill reference.",
        "- Recency-only is a ranking heuristic, not a calibrated probability model.",
        "- SHAP is predictive attribution, not causal evidence.",
        "- Monetary values remain in unverified source units and are not comparable across countries.",
        "- Missing or failed model outputs are not interpreted as successful results.",
        "",
    ])
    path = output_dir / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
