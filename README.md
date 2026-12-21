# RetailGrowth Intelligence

**Production-oriented retail analytics for customer growth, repeat purchase, retention and customer value.**

RetailGrowth Intelligence is an end-to-end data science application built around the UCI Online Retail II transaction dataset. It combines reproducible data preparation, temporal customer features, benchmarked machine-learning models, CLV and survival diagnostics, cohort analysis, monitoring, a FastAPI service and a Streamlit dashboard.

> **Release 0.2.0:** evaluation now includes fold-specific prevalence baselines, Brier skill, calibration error, average-precision lift and a generated results report. Run the pipeline to create current metrics; historical notebook figures must not be treated as v0.2.0 results.

## Live application

- **Streamlit dashboard:** https://retailgrowth-intelligence.streamlit.app/
- **GitHub repository:** https://github.com/Harshithpatali/retailgrowth-intelligence

## What the system does

| Layer | Implementation | Main outputs |
|---|---|---|
| Source ingestion | UCI Online Retail II workbook | Raw transaction data |
| Data quality | Schema, missingness, duplicate, return/cancellation and invalid-value audit | `quality_audit.json` |
| Feature engineering | Cutoff-based customer behaviour and future 90-day labels | `customer_features.parquet` |
| Segmentation | Customer segments and segment profiles | `customer_segments.parquet`, `segment_profiles.csv` |
| Temporal modelling | Logistic regression, HistGradientBoosting, LightGBM and XGBoost | Fold metrics and model reports |
| Baselines | Training-fold prevalence classifier and recency-only ranking heuristic | Baseline metrics per temporal fold |
| Calibration | Brier score, Brier skill, ECE and reliability bins | Model calibration diagnostics |
| Customer value | BG/NBD frequency modelling and guarded Gamma-Gamma diagnostics | CLV diagnostics and holdout predictions |
| Retention | 90-day inactivity and Kaplan-Meier survival | Survival diagnostics and curve |
| Cohorts | Monthly retention matrix and cohort-age profile | Cohort CSV and summary |
| Monitoring | Data-quality rates and feature PSI | Monitoring JSON |
| Serving | Read-only FastAPI API and Streamlit frontend | Dashboard-ready JSON responses |

## Architecture

```mermaid
flowchart TD
    A[UCI Online Retail II] --> B[Ingestion and data quality]
    B --> C[Clean transactions]
    C --> D[Temporal customer features]
    D --> E[Segmentation and model evaluation]
    C --> F[CLV, survival and cohort analysis]
    E --> G[Metrics, calibration and SHAP]
    F --> H[Monitoring and reports]
    G --> H
    H --> I[Manifest and S3-compatible storage]
    I --> J[FastAPI hydration and read-only endpoints]
    J --> K[Streamlit dashboard]
    H --> L[GitHub Actions artifacts]
```

## Modelling and evaluation

### Temporal validation

- Six 90-day-spaced customer snapshots provide up to five prospective test origins.
- A training snapshot is used only after its complete 90-day outcome horizon has matured by the test cutoff.
- Customer IDs, cutoff dates, horizon dates, future targets and raw monetary features are excluded from model inputs.
- Temporal origins are the units used for mean, standard deviation and descriptive 95% Student-t intervals. Origins may be dependent, so intervals are not independent-sample guarantees.

### Baselines and metrics

Every probability-producing model is evaluated against a constant prior-probability classifier trained on the same training fold. Brier skill is calculated against the Brier loss of that training-fold prevalence prediction on the test fold. Average-precision lift is measured against test-fold prevalence.

Reported metrics include:

- Average precision (PR-AUC) and ROC-AUC.
- Brier score and Brier skill versus training-fold prevalence.
- Expected calibration error (ECE) and ten-bin reliability diagnostics.
- Average-precision lift over test-fold prevalence.
- Mean, standard deviation and descriptive 95% t interval across usable temporal origins.

The recency-only baseline is a ranking heuristic and is deliberately not reported as a calibrated probability model. Do not compare its Brier score or ECE with probability models.

### Latest reproducible benchmark run

<small>Full pipeline execution: 21 December 2026 · five temporal test origins · UCI Online Retail II snapshot.</small>

| Model | Average precision | ROC-AUC | Brier | Brier skill | ECE | AP lift |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7273 | 0.7828 | 0.1975 | 0.1983 | 0.1182 | 1.9144× |
| HistGradientBoosting | 0.7228 | 0.7737 | 0.2027 | 0.1780 | 0.1178 | 1.9024× |
| LightGBM | 0.7276 | 0.7773 | 0.1998 | 0.1894 | 0.1134 | 1.9157× |
| XGBoost | 0.7297 | 0.7808 | 0.1984 | 0.1950 | 0.1147 | 1.9213× |

The highest observed average precision in this run was XGBoost (0.7297), narrowly ahead of logistic regression (0.7273). Treat this as a descriptive comparison, not evidence of a statistically meaningful winner; temporal-origin intervals overlap. The generated workflow artifact contains the fold-level metrics and uncertainty intervals. These historical-dataset results are not a guarantee of future production performance.

### Model and business safeguards

- Class weighting is not used in the probability benchmarks because it can distort estimated probabilities.
- LightGBM row subsampling is enabled with `subsample_freq=1`.
- SHAP uses a reproducible, bounded sample. SHAP values are predictive attributions, not causal effects.
- BG/NBD predicts purchase occasions, not profit. Its 90-day holdout is separated from calibration.
- Gamma-Gamma is withheld when currency/customer assumptions are not suitable.
- Monetary values remain in source units; currency is not verified and cross-country monetary comparisons are not valid.
- A 90-day no-purchase definition is an operational churn proxy, not a universal churn definition.
- PSI is a drift-screening signal, not proof of model degradation or churn.

## Repository structure

```text
.
├── app/                         # Streamlit dashboard
├── configs/                     # Project configuration
├── docs/                        # Methodology, data and operations docs
├── notebooks/                   # Exploratory and analysis notebooks
├── reports/                     # Generated metrics and reports
├── scripts/                     # Storage and API verification utilities
├── src/retailgrowth/
│   ├── analytics/                # EDA, segmentation, modelling, CLV, monitoring
│   ├── data/                     # Ingestion, preprocessing, validation, storage
│   ├── features/                 # Temporal customer features and labels
│   ├── models/                   # Model orchestration
│   ├── api.py                    # FastAPI application
│   ├── pipeline.py               # End-to-end pipeline
│   └── reporting.py              # Generated RESULTS.md
├── tests/                        # Unit and API tests
├── .github/workflows/            # CI and analytics automation
├── pyproject.toml
└── requirements.txt
```

## Run locally

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
python -m retailgrowth.pipeline
```

Run the API and dashboard in separate terminals:

```bash
uvicorn retailgrowth.api:app --host 0.0.0.0 --port 8000
RETAILGROWTH_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
```

On Windows PowerShell, set the dashboard URL with:

```powershell
$env:RETAILGROWTH_API_URL = "http://localhost:8000"
streamlit run app/streamlit_app.py
```

## Persistent storage configuration

The API and pipeline use S3-compatible credentials through environment variables. An HF access token is not required for the S3-compatible storage path.

| Variable | Purpose |
|---|---|
| `HF_S3_ENDPOINT_URL` | S3-compatible endpoint |
| `HF_S3_ACCESS_KEY_ID` | Access key ID |
| `HF_S3_SECRET_ACCESS_KEY` | Secret access key |
| `HF_S3_BUCKET` | Bucket name |
| `HF_S3_REGION` | Bucket region |
| `HF_S3_ANALYTICS_PREFIX` | Analytics object prefix |
| `HF_S3_SYNC_ON_STARTUP` | Enable API startup hydration |
| `RETAILGROWTH_API_URL` | Streamlit-to-FastAPI base URL |
| `CORS_ORIGINS` | Allowed browser origins |

Never commit credentials or paste them into issue reports. Keep secrets in GitHub Actions or hosting-provider secret settings.

## API

The read-only API exposes:

| Endpoint | Purpose |
|---|---|
| `GET /` | Service metadata |
| `GET /health` | Liveness |
| `GET /ready` | Analytics readiness |
| `GET /api/v1/overview` | EDA, quality and segment overview |
| `GET /api/v1/quality` | Data-quality audit |
| `GET /api/v1/trends` | Monthly trends, optional country filter |
| `GET /api/v1/segments` | Segment profiles |
| `GET /api/v1/customers` | Filtered and paginated customer list |
| `GET /api/v1/customers/{customer_id}` | Customer detail |
| `GET /api/v1/models` | Model evaluation and temporal benchmarks |
| `GET /api/v1/clv` | CLV diagnostics |
| `GET /api/v1/survival` | Survival diagnostics and curve |
| `GET /api/v1/cohorts` | Cohort summary and retention |
| `GET /api/v1/monitoring` | Data and feature monitoring |
| `GET /api/v1/products` | Product affinity |
| `GET /api/v1/metadata` | Definitions and modelling scope |

Interactive API documentation is available at `/docs` when the service is running.

## Automated workflows

- **CI:** installs the project, compiles Python source/tests, runs pytest and verifies the FastAPI import.
- **Analytics workflow:** runs tests, the complete pipeline, analysis notebooks, storage upload and hydration/API verification when the required repository secrets are configured.
- **Artifacts:** workflow outputs are retained as GitHub Actions artifacts. Executed notebooks are not committed back to the source branch.

A green CI run proves the tests and import check passed. A successful analytics run additionally depends on the configured source data and S3-compatible secrets.

## Generated outputs

The pipeline creates, among other outputs:

- `data/interim/quality_audit.json`
- `data/processed/customer_features.parquet`
- `data/processed/customer_segments.parquet`
- `models/evaluation.json`
- `reports/rolling_backtest.json`
- `reports/boosted_model_benchmarks.json`
- `reports/RESULTS.md`
- `reports/clv_diagnostics.json`
- `reports/clv_holdout_predictions.csv`
- `reports/survival_diagnostics.json`
- `reports/customer_survival_curve.csv`
- `reports/cohort_retention.csv`
- `reports/cohort_retention_long.csv`
- `reports/monitoring_report.json`
- `reports/segment_profiles.csv`
- `reports/product_affinity.csv`

The generated `RESULTS.md` is based on the latest pipeline outputs. Do not manually copy old notebook metrics into it.

## Documentation

- [Methodology and validation safeguards](docs/METHODOLOGY.md)
- [Model card](docs/MODEL_CARD.md)
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [Data storage](docs/DATA_STORAGE.md)
- [Production runbook](docs/PRODUCTION_RUNBOOK.md)
- [Changelog](CHANGELOG.md)

## Dataset citation

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Dataset licence: CC BY 4.0.

## Limitations

This is a portfolio and decision-support analytics application, not a validated production credit, pricing or customer-treatment decision system. Dataset coverage is historical and observational. It cannot establish causal campaign lift, does not identify currency, and may not represent current retail behaviour. Validate the pipeline and business assumptions on the target organisation's data before operational use.
