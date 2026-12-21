# Production runbook

## Architecture

- **Backend:** FastAPI read-only JSON API served by Uvicorn.
- **Frontend:** Streamlit dashboard; it calls the FastAPI API over HTTP.
- **Persistent analytics storage:** Hugging Face S3-compatible bucket.
- **Analytics generation:** Python pipeline and five executed Jupyter notebooks in GitHub Actions.

The backend hydrates generated reports, curated customer datasets and model artefacts from the S3-compatible bucket during process startup. Raw source data remains in its separate source prefix. The backend requires S3-compatible credentials only; an HF access token is not part of this runtime path.

## Reproduce locally

```bash
pip install -r requirements.txt
pip install -e .
# Generate outputs locally if required:
python -m retailgrowth.pipeline
# Configure HF_S3_* environment variables to hydrate persisted results.
uvicorn retailgrowth.api:app --host 0.0.0.0 --port 8000
# In another terminal:
RETAILGROWTH_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
```

## API endpoints

All endpoints are read-only:
- `GET /`
- `GET /health` — liveness check for Render.
- `GET /ready` — readiness check for analytics hydration.
- `GET /api/v1/overview`
- `GET /api/v1/quality`
- `GET /api/v1/trends`
- `GET /api/v1/segments`
- `GET /api/v1/customers`
- `GET /api/v1/customers/{customer_id}`
- `GET /api/v1/models`
- `GET /api/v1/clv`
- `GET /api/v1/survival`
- `GET /api/v1/cohorts`
- `GET /api/v1/monitoring`
- `GET /api/v1/products`
- `GET /api/v1/metadata`

The API does not expose training or data mutation endpoints. `/health` deliberately does not depend on the bucket, so Render can distinguish a running process from unavailable analytics storage. `/ready` remains `not_ready` until all required files are present and the storage manifest is available.

## Persistent analytics storage

The source workbook remains under `retailgrowth/uci-online-retail-ii/`. Generated analytics are uploaded to:

`hf://buckets/Harshith003/credit-risk-storage/retailgrowth/analytics/latest/`

The upload step verifies each object's byte size and writes a SHA-256 manifest. FastAPI downloads the manifest and each listed file at startup, verifies sizes and checksums, and persists the manifest locally. This is required because Render's filesystem is ephemeral.

### Render web service

Create or configure the dedicated Render web service with:
- **Runtime:** Python
- **Branch:** `flagship-analytics`
- **Region:** Singapore
- **Plan:** Free
- **Build command:** `pip install --upgrade pip && pip install -r requirements.txt && pip install -e .`
- **Start command:** `uvicorn retailgrowth.api:app --host 0.0.0.0 --port $PORT`
- **Health check path:** `/health`

Set the following environment variables in the Render service's Environment tab:

| Variable | Value |
| --- | --- |
| `HF_S3_ENDPOINT_URL` | Your Hugging Face S3-compatible endpoint |
| `HF_S3_ACCESS_KEY_ID` | S3 access key ID |
| `HF_S3_SECRET_ACCESS_KEY` | S3 secret access key |
| `HF_S3_BUCKET` | `credit-risk-storage` |
| `HF_S3_REGION` | `us-east-1` |
| `HF_S3_ANALYTICS_PREFIX` | `retailgrowth/analytics/latest` |
| `HF_S3_SYNC_ON_STARTUP` | `true` |
| `CORS_ORIGINS` | Your Streamlit app origin, or `*` during initial API smoke testing |

Keep all credential values in Render environment variables. Do not commit them, paste them into chat, or put them in Streamlit Community Cloud secrets. Use bucket credentials with list/read-object access to the analytics prefix. The API only downloads objects; it does not need bucket write permission. No HF access token is required for the runtime storage connection.

The Streamlit Community Cloud app only needs `RETAILGROWTH_API_URL`, set to the public Render service URL.

## Verification

Run the unit suite:

```bash
pytest -q
```

Run the end-to-end check in an environment with the S3-compatible variables configured:

```bash
python scripts/verify_hf_api_hydration.py
```

That script hydrates into a clean temporary directory, checks the manifest and SHA-256 checksums, and smoke-tests the dashboard's API routes.

## Safeguards and limitations

- Raw and processed data stay outside Git; workflow outputs are also retained as expiring Actions artifacts for reproducibility.
- Credentials are read from environment variables or Actions secrets, never source code.
- Missing customer IDs remain in transaction-level analysis but are excluded from customer modelling.
- Returns, cancellation invoices, non-positive quantities/prices and invalid dates are audited and excluded from positive-sales modelling.
- Revenue remains in source currency; do not aggregate currencies without an explicit conversion policy.
- Model evaluation uses chronological cutoffs. Reassess stability over additional cutoffs before operational decisions.
- Transaction history is observational. Do not claim campaign incrementality or causal lift.
- This is a portfolio research pipeline, not a production revenue decision service. Add access controls, monitoring, drift checks, approval and rollback before business deployment.
