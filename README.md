# RetailGrowth Intelligence

**Evidence-led customer analytics, repeat-purchase prediction, retention intelligence, and product insights for e-commerce.**

[![CI](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/ci.yml/badge.svg?branch=flagship-analytics)](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/ci.yml)
[![Analytics pipeline](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/pipeline.yml/badge.svg?branch=flagship-analytics)](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/pipeline.yml)

**Live dashboard:** https://retailgrowth-intelligence.streamlit.app/  
**Source repository:** https://github.com/Harshithpatali/retailgrowth-intelligence  
**Dataset:** [UCI Online Retail II](https://doi.org/10.24432/C5CG6D)

---

## 1. Project overview

RetailGrowth Intelligence is an end-to-end Data Science and analytics engineering project built on the UCI Online Retail II transaction dataset. It turns historical retail transactions into reusable customer-level datasets, temporal repeat-purchase models, customer segments, retention and survival diagnostics, product affinity outputs, and monitoring reports.

The project is designed to demonstrate the complete lifecycle of an applied analytics system:

1. Acquire and validate transaction data.
2. Audit data quality and apply transparent cleaning rules.
3. Build historical customer features without using future information.
4. Explore sales activity, products, countries, and customer behaviour.
5. Segment customers using country-aware RFM-style features.
6. Evaluate repeat-purchase models with chronological, matured-label validation.
7. Produce purchase-frequency, churn, survival, cohort, and drift diagnostics.
8. Persist generated datasets and reports in S3-compatible object storage.
9. Serve the persisted analytics through a read-only FastAPI service.
10. Present the results in an interactive Streamlit dashboard.

This is a research and decision-support application. It is not a causal marketing attribution system, an automated campaign optimiser, or a production financial forecasting service.

## 2. Live application

Open the [RetailGrowth Intelligence dashboard](https://retailgrowth-intelligence.streamlit.app/) to explore the published analytics.

The dashboard is organised into five workspaces:

| Workspace | What it provides |
| --- | --- |
| **Executive overview** | Transaction, customer, invoice, and country KPIs; monthly invoice and active-customer trends; country-level activity; segment profiles. |
| **Customer intelligence** | Searchable customer explorer with country and segment filters, customer-level features, and repeat-purchase labels. |
| **Retention & CLV** | BG/NBD purchase-frequency diagnostics, holdout error, Kaplan–Meier purchase-active survival, and cohort retention. |
| **Models & monitoring** | Temporal model benchmarks, fold-level metrics, uncertainty summaries, boosted-model results, and monitoring diagnostics. |
| **Data quality** | Quality audit results and data validation indicators. |

The Streamlit application calls the FastAPI backend over HTTP. It does not independently train models when a user opens a dashboard page.

## 3. Dataset and analytical population

The project uses the **UCI Online Retail II** dataset, a historical transaction record covering online retail activity from 2009 to 2011.

The workbook contains invoice-level product lines and fields such as invoice number, stock code, product description, quantity, invoice date, unit price, customer identifier, and country.

A previously verified cleaned analytics run reported the following reference population:

| Dataset measure | Reference count |
| --- | ---: |
| Retained positive-sales transaction rows | 1,007,913 |
| Identified customers | 5,878 |
| Distinct invoices | 40,077 |
| Distinct products (stock codes) | 4,916 |

These are reference-run counts, not hard-coded application constants. The pipeline calculates the corresponding counts from the input workbook on every run; they can change if the source data or cleaning rules change.

**Important currency limitation:** the source does not provide a verified currency mapping for each country. Monetary amounts are therefore retained in source units. The project does not convert currencies and does not rank or aggregate country-level monetary totals as if they shared one currency.

## 4. End-to-end data pipeline

The main orchestration entry point is `src/retailgrowth/pipeline.py`.

```text
UCI Online Retail II workbook
          |
          v
Source acquisition / local workbook
          |
          v
Schema normalisation and data-quality audit
          |
          v
Deduplication + positive-sales filtering
          |
          v
Clean transaction dataset (Parquet)
          |
          +------------------------------+
          |                              |
          v                              v
Exploratory data analysis          Customer snapshots
          |                              |
          v                              v
Country/month/product reports      Historical feature engineering
                                         |
                                         v
                                  90-day future target
                                         |
                       +-----------------+------------------+
                       |                 |                  |
                       v                 v                  v
                 RFM segmentation   Temporal model      Monitoring
                                   evaluation
                       |                 |
                       v                 v
                 Segment profiles   Model metrics,
                                    uncertainty, SHAP
                       |
          +------------+---------------------------+
          |            |              |            |
          v            v              v            v
       Product       BG/NBD       Survival       Cohort
       affinity      diagnostics  analysis       retention
          |            |              |            |
          +------------+--------------+------------+
                                |
                                v
                     Reports + curated datasets
                                |
                                v
                    SHA-256 manifest / S3 upload
                                |
                                v
                   Hugging Face S3-compatible bucket
                                |
                                v
                   FastAPI startup hydration + checks
                                |
                                v
                     Streamlit dashboard over HTTP
```

### 4.1 Source ingestion

The pipeline downloads the configured UCI source workbook when no local source path is supplied. It reads all workbook sheets and combines them into one transaction-level DataFrame.

For reproducibility, a local workbook can also be supplied explicitly:

```bash
python -m retailgrowth.pipeline --source path/to/online_retail_II.xlsx
```

### 4.2 Schema normalisation

The preprocessing layer standardises common source column variants, including:

- `Invoice` / `InvoiceNo`
- `Price` / `UnitPrice`
- `Customer ID` / `CustomerID`

Dates, quantities, prices, identifiers, and text columns are converted to appropriate types before validation and aggregation.

### 4.3 Data-quality audit and cleaning policy

The pipeline records an audit before applying the positive-sales analysis filter. The audit includes:

| Quality measure | Definition |
| --- | --- |
| Input rows | Number of transaction rows read from the workbook. |
| Duplicate rows / duplicate rate | Exact duplicate rows and their share of input rows. |
| Missing-field counts | Missing invoice, stock code, description, quantity, price, date, and customer ID values. |
| Cancelled invoice rows | Invoice identifiers beginning with the cancellation prefix `C`. |
| Non-positive quantities | Rows with quantity less than or equal to zero. |
| Non-positive prices | Rows with price less than or equal to zero. |
| Multi-customer invoices | Invoice identifiers associated with more than one customer ID. |
| Positive line-revenue P99 | 99th percentile of positive quantity × price line values, in source units. |
| High-value line flags | Positive line values above P99, retained and flagged rather than automatically deleted. |
| Retained / excluded rows | Counts after deduplication and positive-sales filtering. |

The modelling and positive-sales analysis dataset follows these rules:

- Remove exact duplicate rows.
- Require a valid invoice date, invoice identifier, and stock code.
- Keep only rows with strictly positive quantity and price.
- Exclude cancellation invoices.
- Preserve rows with missing customer IDs for transaction-level analysis; customer-level modelling excludes records without a customer identifier.
- Flag unusually high positive line values for investigation instead of automatically trimming potentially legitimate purchases.

This separation keeps transaction-level reporting distinct from customer-level modelling.

### 4.4 Persisted intermediate datasets

| Output | Purpose |
| --- | --- |
| `data/interim/clean_transactions.parquet` | Cleaned positive-sales transaction data. |
| `data/interim/quality_audit.json` | Input quality counts and cleaning outcomes. |
| `data/processed/customer_features.parquet` | Customer features and future targets across temporal snapshots. |
| `data/processed/customer_segments.parquet` | Latest-snapshot customer records with segment assignments. |

## 5. Exploratory data analysis

The EDA stage creates country-aware and time-aware reports rather than a single misleading global sales ranking.

Generated outputs include:

- `reports/eda/eda_summary.json`
- `reports/eda/monthly_trends_by_country.csv`
- `reports/eda/country_sales_value_not_comparable.csv`
- `reports/eda/top_products_by_units.csv`
- `reports/eda/monthly_invoices.html`

Core descriptive measures include:

- Number of retained transaction rows.
- First and last transaction dates.
- Distinct identified customers.
- Distinct invoices.
- Distinct stock codes and countries.
- Monthly invoice counts, active customers, units, and source-unit sales values.
- Product demand by units and descriptive source-unit value.

The dashboard uses monthly invoice and customer activity trends to show how observed retail activity changes over time.

## 6. Customer feature engineering

Customer snapshots are generated at historical cut-off dates. For each cut-off, features use only transactions observed on or before that date. The prediction target is calculated from the following 90-day window.

### 6.1 Feature catalogue

| Feature | Definition |
| --- | --- |
| `recency_days` | Days between the snapshot cut-off and the customer's most recent historical purchase. |
| `frequency_invoices` | Number of distinct historical invoices. |
| `monetary_revenue` | Historical line revenue in unverified source units; excluded from classifier inputs. |
| `quantity_sum` | Total historical units purchased. |
| `unique_products` | Number of distinct stock codes purchased. |
| `customer_age_days` | Days from first observed purchase to the snapshot cut-off. |
| `avg_order_value` | Historical source-unit revenue divided by distinct invoices; excluded from classifier inputs. |
| `avg_units_per_invoice` | Historical units divided by distinct invoices. |
| `purchase_rate_per_30d` | Historical invoice frequency scaled by customer age in 30-day units. |
| `median_interpurchase_days` | Median gap between distinct purchase dates. |
| `std_interpurchase_days` | Standard deviation of gaps between distinct purchase dates. |
| `avg_invoice_lines` | Average number of transaction lines per invoice. |
| `avg_distinct_products_per_invoice` | Average distinct products per invoice. |
| `max_invoice_lines` | Maximum number of transaction lines in one invoice. |
| `weekend_purchase_share` | Share of historical transaction rows occurring on weekends. |
| `active_months` | Number of distinct calendar months with historical activity. |
| `monetary_percentile_country` | Customer monetary rank expressed as a percentile within their country. |

### 6.2 Target definition

`repeat_purchase_90d` is a binary target:

- `1`: the customer has at least one invoice in the 90 days after the snapshot cut-off.
- `0`: the customer has no observed invoice in that future window.

The pipeline also records `future_invoices`, `future_revenue`, `cutoff_date`, and `horizon_end` for evaluation and diagnostics. These future-derived fields are not permitted as model inputs.

### 6.3 Leakage and currency safeguards

The classifier feature exclusions are applied consistently across the baseline and boosted-model benchmarks. They include:

- The target `repeat_purchase_90d`.
- Future outcomes `future_revenue` and `future_invoices`.
- Snapshot metadata `cutoff_date` and `horizon_end`.
- Customer identifier.
- Raw `monetary_revenue` and `avg_order_value`.

The country-relative monetary percentile is used instead of raw cross-country monetary values. This reduces currency-comparability risk, but it does not turn the percentile into a measure of profit or causal customer value.

## 7. Customer segmentation

The segmentation stage performs country-aware clustering using a compact RFM-style feature set:

- Recency in days.
- Invoice frequency, transformed with `log1p`.
- Within-country monetary percentile.

Within each country, the features are standardised and K-Means is fitted with a fixed random seed and multiple initialisations. The requested maximum is five clusters; the number is reduced when a country has fewer customers. Groups too small to support at least two clusters retain the unassigned segment value.

Segment profiles are exported by country and segment, including:

- Customer count.
- Median recency.
- Mean invoice frequency.
- Median within-country monetary percentile.
- Observed 90-day repeat-purchase rate.

Segment IDs are cluster labels, not universal customer categories. Their meaning should be interpreted from the corresponding country-level profile.

## 8. Repeat-purchase modelling and evaluation

The supervised learning task estimates whether a customer will make at least one purchase during the next 90 days.

### 8.1 Models

The implemented benchmark set includes:

| Model | Role |
| --- | --- |
| Logistic Regression | Interpretable, regularised baseline with median imputation, feature scaling, and class balancing. |
| HistGradientBoosting | Non-linear tree-based benchmark. |
| LightGBM | Gradient-boosted tree challenger. |
| XGBoost | Gradient-boosted tree challenger. |

The LightGBM and XGBoost runs use the same temporal snapshot and matured-label fold design. Optional model libraries or individual fits may be unavailable; the report records model availability and fold status rather than assuming every model completed.

### 8.2 Temporal validation design

The pipeline creates six snapshots spaced 90 days apart, providing up to five forward test origins.

For each test cut-off:

1. The test set contains customers represented at that snapshot.
2. Training rows are included only when their complete 90-day target horizon has ended on or before the test cut-off.
3. The model is fitted on matured historical examples.
4. Predictions are evaluated on the future snapshot.
5. Fold-level metrics and training/test row counts are saved.

This avoids training on labels whose future observation window would not yet have been known at the simulated prediction date. It is more realistic than a random train/test split for this time-dependent task.

### 8.3 Classification metrics

| Metric | What it measures | Preferred direction |
| --- | --- | --- |
| **Average Precision (AP)** | Precision-recall ranking quality; useful when repeat-purchase classes are imbalanced. | Higher |
| **ROC-AUC** | Ability to rank positive examples above negative examples across thresholds. | Higher |
| **Brier score** | Mean squared error of predicted probabilities against binary outcomes; reflects probability accuracy. | Lower |
| **Positive-class prevalence** | Share of test customers who actually purchased in the 90-day horizon. | Context metric, not an optimisation target |

Average Precision should be interpreted alongside test prevalence. ROC-AUC alone can look healthy on an imbalanced dataset while precision at a practical outreach capacity remains limited.

### 8.4 Metrics across temporal origins

The reports include fold-level results and across-origin summaries:

- Mean metric across valid temporal origins.
- Standard deviation across origins.
- Number of valid origins.
- 95% Student-t interval for the mean when multiple origins are available.

The temporal origins may be dependent because customers can appear in more than one snapshot. Therefore, these intervals are descriptive measures of temporal variation, not formal independent-sample confidence guarantees.

### 8.5 Decision-focused validation and model review

The flagship analytics branch also includes a decision-focused validation layer intended to assess whether a model is useful at realistic review or outreach capacity. Its diagnostics cover:

- Paired fold comparisons against baselines and candidate models.
- Calibration curves and Expected Calibration Error (ECE).
- Prevalence, recency, and frequency baselines.
- Precision, recall, and lift at 5%, 10%, and 20% selection capacity.
- Country, recency, and frequency segment diagnostics.
- A conservative model-selection gate that indicates review eligibility, not automatic production approval.

The model-selection process should consider stability, calibration, lift, operational capacity, and segment behaviour—not simply choose the model with the largest single ROC-AUC value.

### 8.6 Explainability

SHAP feature attributions are generated for supported fitted tree models when the required packages and fit are available. These values describe how model inputs contribute to model predictions; they do not establish that a feature causes repeat purchase.

## 9. Purchase frequency and CLV diagnostics

The project uses the BG/NBD model to estimate expected future purchase occasions from historical purchase behaviour.

### 9.1 BG/NBD setup

- Calibration and holdout periods are separated by a 90-day boundary.
- Purchase occasions are based on distinct customer purchase dates, so multiple invoice lines on one date do not inflate purchase frequency.
- Frequency, recency, and customer age (T) are validated.
- The model requires (0 \\leq recency \\leq T) and positive observation time.
- The same time scale is used for recency, (T), and the prediction horizon.
- Expected purchases are generated for a 90-day horizon.

### 9.2 Holdout metrics

| Metric | Meaning |
| --- | --- |
| Holdout purchase-day MAE | Mean absolute difference between predicted and observed distinct purchase days in the holdout period. |
| Holdout purchase-day RMSE | Root mean squared prediction error; larger errors receive more weight. |
| Customers scored | Number of calibration customers with valid finite non-negative predictions. |
| Actual mean purchase days | Mean observed distinct purchase days in the holdout. |
| Predicted mean purchase days | Mean BG/NBD expected purchase occasions for the holdout horizon. |

These metrics assess purchase-frequency diagnostics. **BG/NBD does not predict profit, revenue, or true customer lifetime value by itself.**

### 9.3 Gamma-Gamma safeguards

Gamma-Gamma monetary modelling is only fitted when the repeat-customer monetary assumptions and sample-size checks pass. It is deliberately withheld when multiple countries are pooled because the source currency is not verified. A monetary model should only be fitted within a group with a defensible common-currency interpretation.

## 10. Churn and survival analysis

The operational inactivity definition is:

> A customer is considered inactive when no purchase is observed for 90 days before the dataset end.

This is an analytical rule for this project, not a universal definition of churn.

The survival analysis uses a Kaplan–Meier estimator with right-censoring at the end of the observation period. A customer whose 90-day inactivity event has not been observed by the dataset end is treated as right-censored rather than automatically labelled as a churn event.

Reported diagnostics include:

- Number of customers included.
- Observed 90-day inactivity events.
- Right-censored customers.
- Median time to the defined inactivity event.
- Survival estimates at 90, 180, and 365 days.
- Latest-snapshot no-purchase rate over the 90-day target window.

The finite observation period limits long-horizon interpretation. Survival estimates should not be treated as guaranteed future customer lifetimes.

## 11. Cohort retention

Customers are assigned to monthly acquisition cohorts based on their first observed purchase month.

For each cohort and cohort age:

`Retention = Active customers in cohort-month / Original cohort size`

Outputs include:

- Monthly cohort retention matrix.
- Long-format cohort retention data.
- Active customers and cohort sizes.
- Retention percentage by cohort age.
- Historical mean retention by cohort age as a transparent baseline.

The age-based average is a descriptive benchmark, not a validated forecast of future retention.

## 12. Product affinity

The product analytics module generates a product-affinity output from the cleaned transaction data. It supports product-level exploration and demand analysis in the dashboard/API layer. The EDA process separately exports the top products by units.

Product activity is descriptive: observed co-purchase or product-level patterns should not be interpreted as causal cross-sell effects without an appropriate experiment.

## 13. Monitoring and drift diagnostics

The monitoring stage produces data-quality and feature-distribution checks alongside model performance tracking.

### 13.1 Data-quality indicators

- Missing customer ID rate.
- Duplicate rate.
- Non-positive quantity rate.
- Non-positive price rate.
- Current cleaned transaction row count.

### 13.2 Population Stability Index (PSI)

PSI is calculated for selected customer features by comparing an earlier snapshot distribution with a later snapshot distribution. The monitored features include:

- Recency.
- Invoice frequency.
- Country-relative monetary percentile.
- Unique products.

For recency, the report also records reference/current median, mean, and 90th percentile to help explain the direction of change.

The project's screening bands are:

| PSI | Screening interpretation |
| --- | --- |
| Less than 0.10 | Low distribution shift |
| 0.10 to less than 0.25 | Moderate distribution shift |
| 0.25 or higher | High distribution shift |

PSI is a screening signal, not proof of model failure. Investigate seasonality, country mix, segment composition, source changes, and business context before taking action.

## 14. Generated artefacts and reports

The pipeline writes outputs to predictable paths so that the dashboard, API, and validation scripts can consume them.

| Output path | Contents |
| --- | --- |
| `data/interim/quality_audit.json` | Data-quality audit. |
| `data/interim/clean_transactions.parquet` | Clean transaction-level dataset. |
| `data/processed/customer_features.parquet` | Temporal customer feature snapshots and targets. |
| `data/processed/customer_segments.parquet` | Latest customer segment dataset. |
| `models/evaluation.json` | Baseline temporal evaluation summary. |
| `reports/rolling_backtest.json` | Fold-level baseline results and uncertainty summaries. |
| `reports/boosted_model_benchmarks.json` | LightGBM/XGBoost benchmark results and explainability outputs where available. |
| `reports/model_validation.json` | Decision-focused validation diagnostics when generated by the validation workflow. |
| `reports/model_comparison.md` | Human-readable model comparison when generated. |
| `reports/clv_diagnostics.json` | BG/NBD and Gamma-Gamma diagnostics. |
| `reports/clv_holdout_predictions.csv` | Customer-level predicted and observed holdout purchase occasions. |
| `reports/survival_diagnostics.json` | Churn event and survival summary. |
| `reports/customer_survival_curve.csv` | Kaplan–Meier survival curve. |
| `reports/cohort_summary.json` | Cohort-level summary and baseline description. |
| `reports/cohort_retention.csv` | Cohort retention matrix. |
| `reports/cohort_retention_long.csv` | Long-format cohort retention. |
| `reports/retention_age_profile_baseline.csv` | Descriptive retention-by-age baseline. |
| `reports/monitoring_report.json` | Data-quality and PSI diagnostics. |
| `reports/segment_profiles.csv` | Country/segment profiles. |
| `reports/product_affinity.csv` | Product affinity output. |
| `reports/eda/` | EDA summary, monthly trends, country summaries, and product reports. |

Some report files are generated at runtime and are not committed to Git. The dashboard reads published analytics from the configured API/storage path.

## 15. Application and deployment architecture

### 15.1 High-level components

| Component | Technology | Responsibility |
| --- | --- | --- |
| Analytics pipeline | Python, pandas, NumPy, scikit-learn | Ingestion, cleaning, feature engineering, modelling, and reports. |
| Advanced analytics | LightGBM, XGBoost, SHAP, lifetimes, lifelines, SciPy | Boosted models, explainability, purchase-frequency and survival diagnostics, statistical summaries. |
| API | FastAPI + Uvicorn | Read-only JSON endpoints for analytics artefacts. |
| Dashboard | Streamlit + Plotly | Interactive presentation and exploration. |
| Persistent object storage | Hugging Face S3-compatible storage | Durable analytics artefacts and manifest. |
| API hosting | Render | Runs the FastAPI service. |
| Dashboard hosting | Streamlit Community Cloud | Hosts the Streamlit application. |
| Automation | GitHub Actions | Tests, pipeline execution, notebook execution, storage sync, hydration/API checks, and workflow artifacts. |

### 15.2 FastAPI service

The API implementation is `src/retailgrowth/api.py`. It is read-only: it serves generated files and does not train models or mutate analytics data in response to dashboard requests.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Service information and useful links. |
| GET | `/health` | Process liveness. |
| GET | `/ready` | Required outputs and storage-manifest readiness. |
| GET | `/api/v1/overview` | EDA summary, quality audit, segment profiles, country summary. |
| GET | `/api/v1/quality` | Data-quality audit. |
| GET | `/api/v1/trends` | Monthly country trends; supports a country filter. |
| GET | `/api/v1/segments` | Segment profiles and customer count. |
| GET | `/api/v1/customers` | Customer search, country/segment filters, pagination. |
| GET | `/api/v1/customers/{customer_id}` | Individual customer detail. |
| GET | `/api/v1/models` | Model evaluation, rolling backtest, boosted benchmarks. |
| GET | `/api/v1/clv` | Purchase-frequency / CLV diagnostics. |
| GET | `/api/v1/survival` | Survival diagnostics and curve. |
| GET | `/api/v1/cohorts` | Cohort summary and retention data. |
| GET | `/api/v1/monitoring` | Monitoring and drift report. |
| GET | `/api/v1/products` | Product affinity rows; supports a bounded limit. |
| GET | `/api/v1/metadata` | Project, dataset, horizon, and interpretation metadata. |

Interactive API documentation is available at `/docs` on the deployed FastAPI service.

**Liveness and readiness are intentionally different:**

- `/health` reports whether the API process is alive. It does not require the object-storage bucket to be available.
- `/ready` checks that the required analytics outputs and manifest are present. It reports whether the service has the analytics data needed to serve the dashboard.

This distinction helps prevent a temporary storage outage from causing a Render restart loop while still exposing an unavailable analytics state.

### 15.3 Hugging Face S3-compatible storage

The storage layer uses `boto3` against the S3-compatible endpoint. It does not require an HF access token when valid S3 credentials are configured.

The upload process:

1. Collects files from `reports/`, `models/`, `data/interim/`, and `data/processed/`.
2. Uploads each file under the configured analytics prefix.
3. Verifies the remote object size using object metadata.
4. Calculates a local SHA-256 checksum for each file.
5. Writes and uploads `reports/hf_analytics_manifest.json`.

At API startup, the backend:

1. Downloads the manifest.
2. Validates every manifest path to prevent path traversal.
3. Downloads each listed object.
4. Verifies the downloaded byte size.
5. Recomputes and compares the SHA-256 checksum.
6. Makes the hydrated artefacts available to the API.

This is important because the Render service filesystem is ephemeral. The bucket is the persistent store; the API hydrates its local working copy at startup.

### 15.4 Environment variables

Configure credentials in GitHub Actions secrets and the Render service environment. Never commit credential values.

| Variable | Purpose |
| --- | --- |
| `HF_S3_ENDPOINT_URL` | S3-compatible endpoint URL. |
| `HF_S3_ACCESS_KEY_ID` | S3 access key ID. |
| `HF_S3_SECRET_ACCESS_KEY` | S3 secret access key. |
| `HF_S3_BUCKET` | Bucket name. |
| `HF_S3_REGION` | S3 region (project configuration uses `us-east-1`). |
| `HF_S3_ANALYTICS_PREFIX` | Analytics object prefix (project configuration uses `retailgrowth/analytics/latest`). |
| `HF_S3_SYNC_ON_STARTUP` | Enables/disables API startup hydration. |
| `RETAILGROWTH_API_URL` | Base URL used by the Streamlit dashboard. |
| `RETAILGROWTH_DATA_ROOT` | Optional local root directory for analytics files. |
| `CORS_ORIGINS` | Allowed browser origins for the API. |

The Render Blueprint defines the API service on the `flagship-analytics` branch in the Singapore region, with Uvicorn as the start command and `/health` as its liveness check. Keep the dashboard's `RETAILGROWTH_API_URL` pointed at the deployed API service.

## 16. GitHub Actions automation

The analytics workflow is defined in `.github/workflows/pipeline.yml`. It can run manually and on relevant pushes to the configured branches.

The workflow performs the following sequence:

1. Checks out the repository and configures Python 3.11.
2. Installs project dependencies and notebook tooling.
3. Runs the automated test suite.
4. Executes the complete analytics pipeline.
5. Executes the five analysis notebooks for reproducible tables and plots.
6. Uploads and verifies generated analytics in Hugging Face S3-compatible storage.
7. Runs the hydration and FastAPI endpoint verification script.
8. Uploads reports, notebooks, model evaluation, and processed data as a 30-day GitHub Actions artifact.

The separate CI workflow runs tests and verifies that the FastAPI application imports successfully.

Notebook execution outputs are retained as workflow artifacts; they are not required to be committed back to the source branch. This keeps generated notebook output from competing with concurrent workflow commits.

Useful repository links:

- [GitHub Actions](https://github.com/Harshithpatali/retailgrowth-intelligence/actions)
- [CI workflow](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/ci.yml)
- [Analytics pipeline workflow](https://github.com/Harshithpatali/retailgrowth-intelligence/actions/workflows/pipeline.yml)
- [Production runbook](docs/PRODUCTION_RUNBOOK.md)

## 17. Testing and verification

Run the unit tests:

```bash
pytest -q
```

The API test suite covers health and metadata responses, readiness when files are missing, customer search and detail routes, invalid product limits, missing required overview data, required-output readiness, and protection against analytics paths escaping the configured data root.

To verify a full storage round trip and the API contract in an environment with S3 credentials:

```bash
python scripts/verify_hf_api_hydration.py
```

The verification script downloads the analytics manifest and files into a clean temporary directory, checks the required outputs and readiness state, and smoke-tests the API routes—including customer detail lookup.

For a deployed service, verify in this order:

1. `/health` returns HTTP 200.
2. `/ready` reports `ready` and the expected storage state.
3. `/docs` loads the API schema.
4. Overview, trends, customer, model, CLV, survival, cohort, product, and monitoring endpoints return the expected response structures.
5. All five Streamlit workspaces render their data.
6. Render logs show no hydration errors or repeated API failures.

A successful liveness check alone is not proof that analytics hydration or every dashboard endpoint is working.

## 18. Run locally

### Requirements

- Python 3.10 or newer.
- Git.
- Access to the UCI Online Retail II workbook, or a local copy.
- S3-compatible credentials only if you want to upload/download persisted analytics.

### Setup

```bash
git clone https://github.com/Harshithpatali/retailgrowth-intelligence.git
cd retailgrowth-intelligence

python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and the project:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Run tests and generate analytics:

```bash
pytest -q
python -m retailgrowth.pipeline
```

Start the API:

```bash
uvicorn retailgrowth.api:app --host 0.0.0.0 --port 8000
```

In a second terminal, point Streamlit at the local API:

**Windows PowerShell**
```powershell
$env:RETAILGROWTH_API_URL = "http://localhost:8000"
streamlit run app/streamlit_app.py
```

**macOS / Linux**
```bash
export RETAILGROWTH_API_URL="http://localhost:8000"
streamlit run app/streamlit_app.py
```

If you want the API to hydrate from the remote bucket on startup, configure the required `HF_S3_*` environment variables first. To use only locally generated outputs, set `HF_S3_SYNC_ON_STARTUP=false`.

## 19. Analysis notebooks

The `notebooks/` directory contains five analysis notebooks:

1. `00_data_understanding_and_quality.ipynb` — dataset profile, schema, cleaning, and quality audit.
2. `01_exploratory_data_analysis.ipynb` — transaction activity, country mix, product demand, and distributions.
3. `02_customer_features_and_segmentation.ipynb` — customer snapshots, feature relationships, and segment profiles.
4. `03_temporal_repeat_purchase_modelling.ipynb` — temporal validation, classification metrics, uncertainty, and explainability.
5. `04_clv_survival_cohorts_and_monitoring.ipynb` — purchase-frequency diagnostics, survival, cohorts, and PSI monitoring.

To execute locally after generating the pipeline outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## 20. Technology stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Data manipulation | pandas, NumPy, PyArrow |
| Statistical analysis | SciPy, statsmodels |
| Machine learning | scikit-learn, LightGBM, XGBoost |
| Explainability | SHAP |
| Purchase-frequency modelling | lifetimes (BG/NBD, Gamma-Gamma) |
| Survival analysis | lifelines (Kaplan–Meier) |
| Visualisation | Plotly |
| Dashboard | Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| Storage | Hugging Face S3-compatible storage, boto3 |
| Testing and quality | pytest, Ruff |
| Automation | GitHub Actions |
| Deployment | Render, Streamlit Community Cloud |

## 21. Limitations and responsible interpretation

- **Currency is unverified.** Monetary values remain in source units and must not be compared across countries.
- **Observational data is not causal evidence.** The analysis cannot establish campaign incrementality, marketing lift, or causal drivers of repeat purchase.
- **Repeat purchase is horizon-specific.** The target is at least one purchase in a 90-day window.
- **Churn is operationally defined.** The 90-day inactivity rule is a project convention, not a universal customer churn definition.
- **Temporal folds are limited and dependent.** Across-origin uncertainty summaries are descriptive.
- **BG/NBD predicts purchase occasions.** It does not directly estimate profit or lifetime monetary value.
- **Gamma-Gamma is conditional.** It is withheld when currency pooling or model assumptions make fitting inappropriate.
- **Survival estimates are bounded by observation.** Right-censoring is handled, but a short dataset history limits long-horizon conclusions.
- **SHAP is not causal.** Feature attribution explains model behaviour, not real-world intervention effects.
- **PSI is a screening measure.** Drift thresholds should trigger investigation, not automatic model replacement.
- **Segment labels are relative.** K-Means segment IDs do not have fixed business meanings across countries or runs.
- **This is a portfolio research platform.** Business deployment would require additional access controls, operational alerting, governance, approval, and rollback processes.

## 22. Future improvements

Potential next steps include:

- Add automated API latency and error-rate monitoring with external uptime alerts.
- Add explicit data and model version metadata to every published report.
- Extend temporal evaluation with additional observation windows as new data becomes available.
- Add business-facing segment descriptions generated from measured segment profiles.
- Evaluate calibration and capacity-based metrics on a larger set of temporal origins.
- Add access control and operational governance before exposing customer-level analytics to business users.

## 23. Repository structure

```text
retailgrowth-intelligence/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── interim/
│   └── processed/
├── docs/
│   └── PRODUCTION_RUNBOOK.md
├── models/
├── notebooks/
│   ├── 00_data_understanding_and_quality.ipynb
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_customer_features_and_segmentation.ipynb
│   ├── 03_temporal_repeat_purchase_modelling.ipynb
│   └── 04_clv_survival_cohorts_and_monitoring.ipynb
├── reports/
├── scripts/
│   └── verify_hf_api_hydration.py
├── src/
│   └── retailgrowth/
│       ├── analytics/
│       ├── data/
│       ├── features/
│       ├── models/
│       ├── api.py
│       └── pipeline.py
├── tests/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── pipeline.yml
├── pyproject.toml
├── render.yaml
├── requirements.txt
└── README.md
```

Generated data, model outputs, credentials, and local environment files should not be committed unless there is a specific reproducibility reason and the files are safe to publish.

## 24. Data source and attribution

Chen, D. (2012). **Online Retail II**. UCI Machine Learning Repository.  
https://doi.org/10.24432/C5CG6D

Dataset licence: **CC BY 4.0**. Please retain the dataset attribution when redistributing derived materials where required by the licence.

---

**Built as an end-to-end Data Science portfolio project:** from raw transaction data and temporal model evaluation to a persisted analytics API and interactive business dashboard.
