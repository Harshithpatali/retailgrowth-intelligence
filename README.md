# RetailGrowth Intelligence

**Evidence-led e-commerce customer, retention and product analytics**

A reproducible Data Science platform built on UCI Online Retail II. The pipeline covers quality auditing, country-aware descriptive analysis, customer features, temporal modelling, probabilistic purchase-frequency diagnostics, survival analysis, cohort retention, explainability and monitoring.

## Implemented analytics

- **Data quality:** schema checks, duplicate/return/cancellation audit, missing customer IDs and invalid values.
- **Currency-safe reporting:** monetary values are explicitly labelled source units. Country-level reporting is separated; no cross-country monetary ranking or aggregate is treated as a common currency.
- **Customer features:** recency, frequency, purchase rate, units, customer age and within-country monetary percentile. Raw monetary values and customer IDs are excluded from predictive features.
- **Temporal validation:** six 90-day-spaced snapshots (up to five test origins); training rows are admitted only after their full 90-day outcome horizon has matured.
- **Uncertainty estimates:** mean, standard deviation and 95% Student-t intervals for average precision, ROC-AUC and Brier score across temporal origins. These are descriptive because origins may be dependent.
- **Repeat purchase:** logistic regression and HistGradientBoosting benchmarks, with average precision, ROC-AUC and Brier score.
- **Boosted models:** LightGBM and XGBoost evaluated on the same matured temporal folds; SHAP feature attributions are exported when the packages and fit permit.
- **Decision-focused validation:** paired fold differences for all candidate models and baselines, descriptive uncertainty intervals, calibration curves/ECE, prevalence and recency baselines, intervention precision/recall/lift at 5/10/20% capacity, and country/recency/frequency segment diagnostics. A conservative model-selection gate produces review eligibility, never automatic deployment approval.
- **CLV diagnostics:** BG/NBD purchase-frequency model with explicit calibration/holdout windows and holdout purchase-day MAE/RMSE. Gamma-Gamma monetary fitting is withheld when multiple countries are pooled; BG/NBD purchase counts are not profit or lifetime value.
- **Churn and survival:** 90-day inactivity event definition, right-censored Kaplan-Meier curve and latest-snapshot no-purchase summary.
- **Cohorts:** monthly customer retention matrix and retention-by-cohort-age baseline profile.
- **Monitoring:** data-quality rates, feature PSI, recency distribution diagnostics and business interpretation, plus per-origin model metrics.
- **Dashboard:** executive overview, country filter, data quality, customer-level explorer, CLV/survival, cohorts, model benchmarks and monitoring.

## Analysis notebooks

The `notebooks/` directory contains five executed, end-to-end notebooks:

1. `00_data_understanding_and_quality.ipynb` — dataset profile, cleaning decisions and quality audit.
2. `01_exploratory_data_analysis.ipynb` — transaction activity, country mix, product demand and distributions.
3. `02_customer_features_and_segmentation.ipynb` — temporal customer features, segment profiles and feature relationships.
4. `03_temporal_repeat_purchase_modelling.ipynb` — matured rolling-origin evaluation, uncertainty intervals and SHAP.
5. `04_clv_survival_cohorts_and_monitoring.ipynb` — BG/NBD holdout diagnostics, survival, cohorts and PSI drift.

The analytics workflow executes these notebooks after the pipeline. It saves outputs in the notebook files and commits the executed notebooks to `flagship-analytics`, so tables and plots appear below their source cells on GitHub. To execute locally after running the pipeline: `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.

## Run locally

```bash
python -m venv .venv
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
python -m retailgrowth.pipeline
streamlit run app/streamlit_app.py
```

Configure the Hugging Face S3-compatible bucket credentials using environment variables. The FastAPI service reads these credentials directly and does not require an HF access token. Never commit secret values:
`HF_S3_ACCESS_KEY_ID`, `HF_S3_SECRET_ACCESS_KEY`, `HF_S3_ENDPOINT_URL`, `HF_S3_BUCKET`, `HF_S3_REGION`, `HF_S3_ANALYTICS_PREFIX`.

## Outputs

- `data/interim/quality_audit.json`, `clean_transactions.parquet`
- `data/processed/customer_features.parquet`, `customer_segments.parquet`
- `models/evaluation.json`
- `reports/rolling_backtest.json`, `boosted_model_benchmarks.json`, `model_validation.json`, `model_comparison.md`
- `reports/clv_diagnostics.json`, `clv_holdout_predictions.csv`, `survival_diagnostics.json`, `customer_survival_curve.csv`
- `reports/cohort_retention.csv`, `cohort_retention_long.csv`, `monitoring_report.json`
- `reports/segment_profiles.csv`, `product_affinity.csv`, country-level EDA outputs

GitHub Actions runs tests and the complete analytics pipeline on relevant pushes and manual dispatch. Run outputs are retained as a 30-day workflow artifact.

## Interpretation safeguards

- Source currency is not identified and FX conversion is not performed. Monetary values are not comparable across countries.
- BG/NBD estimates expected purchase occasions, not profit. Gamma-Gamma monetary modelling requires its assumptions to pass diagnostics and should be fitted within a verified currency group.
- The 90-day inactivity rule is an operational definition, not a universal truth about churn.
- Kaplan-Meier estimates account for right-censoring; the dataset's short observation period limits long-horizon inference.
- SHAP describes model attribution, not causal effects.
- Cohort-age retention averages are a baseline, not evidence of a validated business forecast.
- PSI is a drift-screening statistic; investigate operational and segment context before acting.
- Transaction data is observational and does not establish campaign lift or causal impact.

## Source

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. CC BY 4.0.



## Production deployment and reliability

### Service topology

`app/streamlit_app.py` is the Streamlit presentation layer. It calls the read-only FastAPI service in `src/retailgrowth/api.py`. The API hydrates generated analytics from the Hugging Face S3-compatible bucket configured with the `HF_S3_*` environment variables. GitHub Actions runs the analytics pipeline, validates outputs, verifies bucket upload/download, and stores reproducible run outputs as workflow artifacts.

### Render configuration

The repository's `render.yaml` defines the FastAPI web service. Configure these secrets in the Render service environment (never in source control):

- `HF_S3_ENDPOINT_URL`
- `HF_S3_ACCESS_KEY_ID`
- `HF_S3_SECRET_ACCESS_KEY`

Confirm `HF_S3_BUCKET`, `HF_S3_REGION`, and `HF_S3_ANALYTICS_PREFIX` match the bucket and prefix used by the successful analytics workflow. Keep `HF_S3_SYNC_ON_STARTUP=true` when the service should hydrate persisted data at startup.

### Production verification

After each deployment, check:

1. `/health` — process liveness only; HTTP 200 does not guarantee analytics are available.
2. `/ready` — required analytics files and storage manifest are present.
3. `/docs` — inspect the published API contract.
4. The dashboard pages — confirm each page loads its corresponding API data.
5. Render application logs — inspect hydration failures, HTTP 5xx responses, and slow request durations.

A Render free instance can sleep while idle and has limited CPU/memory. The first request after inactivity can therefore be slower than subsequent requests. Do not treat a successful health check as proof that every analytics endpoint is healthy.

### Reliability checklist

- Keep liveness checks independent of remote object-storage availability so a temporary bucket outage does not cause restart loops.
- Make readiness depend on completed hydration and the required analytics files.
- Cache parsed analytics files by modification time to avoid repeatedly parsing large CSV and Parquet files.
- Record request counts, error counts, and per-route latency; use an external uptime monitor for alerts because process-local counters reset on restarts.
- Use bounded HTTP timeouts and a small retry policy in the Streamlit client for transient connection failures. Do not retry non-retryable 4xx responses.
- Verify the complete dashboard against the deployed API after every release.


## Application architecture

RetailGrowth Intelligence includes a read-only FastAPI backend (`src/retailgrowth/api.py`) and a Streamlit dashboard (`app/streamlit_app.py`). See [the production runbook](docs/PRODUCTION_RUNBOOK.md) for local startup and deployment configuration. The API exposes health/readiness checks, overview, trends, customer search, retention, CLV diagnostics, model evaluation and monitoring. It serves generated outputs and does not retrain models on API requests.
