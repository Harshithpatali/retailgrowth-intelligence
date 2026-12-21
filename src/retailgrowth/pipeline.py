"""End-to-end RetailGrowth Intelligence pipeline."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from retailgrowth.analytics.basket import product_affinity
from retailgrowth.analytics.eda import run_eda
from retailgrowth.analytics.segmentation import segment_customers, segment_profiles
from retailgrowth.analytics.advanced import (clv_analysis, churn_survival, cohort_analysis, monitoring, rolling_backtest)
from retailgrowth.analytics.boosted_models import run_boosted_benchmarks
from retailgrowth.analytics.model_validation import build_model_validation_report
from retailgrowth.reporting import write_results
from retailgrowth.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from retailgrowth.data.preprocessing import clean_transactions
from retailgrowth.data.source import download_source
from retailgrowth.features.customer import build_customer_snapshot
from retailgrowth.models.customer_models import train_customer_models

def load_workbook(path: Path) -> pd.DataFrame:
    workbook = pd.ExcelFile(path)
    return pd.concat([pd.read_excel(path, sheet_name=s) for s in workbook.sheet_names], ignore_index=True)

def run_pipeline(source_path: Path | None = None) -> dict:
    reports = Path("reports")
    for folder in (RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, reports, Path("models")):
        folder.mkdir(parents=True, exist_ok=True)
    source_path = source_path or download_source()
    raw = load_workbook(source_path)
    clean, audit = clean_transactions(raw)
    clean.to_parquet(INTERIM_DATA_DIR / "clean_transactions.parquet", index=False)
    (INTERIM_DATA_DIR / "quality_audit.json").write_text(json.dumps(audit, indent=2))
    eda = run_eda(clean, reports / "eda")
    latest = clean.InvoiceDate.max().normalize()
    # Six 90-day-spaced origins provide five prospective test folds.
    # Each prior 90-day target window matures exactly by the next origin.
    cutoffs = [latest-pd.Timedelta(days=d) for d in (540,450,360,270,180,90)]
    snapshots = [build_customer_snapshot(clean,c,90) for c in cutoffs
        if (clean.InvoiceDate<=c).any() and (clean.InvoiceDate>c+pd.Timedelta(days=90)).any()]
    if len(snapshots)<2:
        raise ValueError("Insufficient date coverage for at least two matured temporal snapshots.")
    snapshot = pd.concat(snapshots, ignore_index=True)
    snapshot.to_parquet(PROCESSED_DATA_DIR / "customer_features.parquet", index=False)
    latest_snapshot = snapshot.loc[snapshot.cutoff_date == max(snapshot.cutoff_date)]
    segmented = segment_customers(latest_snapshot)
    segmented.to_parquet(PROCESSED_DATA_DIR / "customer_segments.parquet", index=False)
    segment_profiles(segmented).to_csv(reports / "segment_profiles.csv", index=False)
    product_affinity(clean).to_csv(reports / "product_affinity.csv", index=False)
    evaluation = train_customer_models(snapshot, Path("models"))
    rolling = rolling_backtest(snapshot, reports)
    boosted = run_boosted_benchmarks(snapshot, reports)
    model_validation = build_model_validation_report(snapshot, reports)
    clv = clv_analysis(clean, reports)
    survival = churn_survival(clean, snapshot, reports)
    cohorts = cohort_analysis(clean, reports)
    (reports / "cohort_summary.json").write_text(json.dumps(cohorts, indent=2))
    monitor = monitoring(clean, snapshot, reports)
    write_results(reports, evaluation, rolling, boosted, clv, survival, cohorts, monitor,
                  model_validation=model_validation)
    return {"quality": audit, "eda": eda, "evaluation": evaluation,
            "rolling_backtest": rolling, "boosted_models": boosted, "model_validation": model_validation, "clv": clv, "survival": survival,
            "cohorts": cohorts, "monitoring": monitor}

def main() -> None:
    parser=argparse.ArgumentParser(description="Run RetailGrowth Intelligence.")
    parser.add_argument("--source",type=Path,help="Local Online Retail II workbook path.")
    args=parser.parse_args()
    print(json.dumps(run_pipeline(args.source),indent=2,default=str))

if __name__=="__main__":
    main()
