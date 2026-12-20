"""FastAPI read-only analytics API for RetailGrowth Intelligence."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from retailgrowth.data.storage import download_analytics

logger = logging.getLogger("retailgrowth.api")
HYDRATION: dict[str, Any] = {"status": "not_started", "started_at": None, "completed_at": None, "error": None}
_METRICS_LOCK = threading.Lock()
_METRICS: dict[str, Any] = {"requests": 0, "errors": 0, "total_latency_ms": 0.0, "routes": defaultdict(dict)}
_JSON_CACHE: dict[str, tuple[int, Any]] = {}
_FRAME_CACHE: dict[str, tuple[int, pd.DataFrame]] = {}
DATA_ROOT = Path(os.getenv("RETAILGROWTH_DATA_ROOT", ".")).resolve()
REQUIRED_OUTPUTS = (
    "reports/eda/eda_summary.json",
    "reports/eda/monthly_trends_by_country.csv",
    "reports/segment_profiles.csv",
    "data/interim/quality_audit.json",
    "data/processed/customer_segments.parquet",
    "models/evaluation.json",
)


def _path(relative: str) -> Path:
    """Resolve an analytics path and reject paths escaping DATA_ROOT."""
    root = DATA_ROOT.resolve()
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise HTTPException(status_code=400, detail="Invalid analytics path.")
    return candidate


def _json(relative: str, required: bool = False) -> dict[str, Any] | None:
    path = _path(relative)
    if not path.is_file():
        if required:
            raise HTTPException(status_code=503, detail=f"Analytics output not available: {relative}")
        return {"status": "not_available", "message": f"Analytics output not available: {relative}"}
    try:
        stamp = path.stat().st_mtime_ns
        cached = _JSON_CACHE.get(str(path))
        if cached and cached[0] == stamp:
            return cached[1]
        value = json.loads(path.read_text(encoding="utf-8"))
        _JSON_CACHE[str(path)] = (stamp, value)
        return value
    except (OSError, json.JSONDecodeError) as exc:
        if required:
            raise HTTPException(status_code=503, detail=f"Analytics output unreadable: {relative}") from exc
        return None


def _frame(relative: str, required: bool = False) -> pd.DataFrame:
    path = _path(relative)
    if not path.is_file():
        if required:
            raise HTTPException(status_code=503, detail=f"Analytics output not available: {relative}")
        return pd.DataFrame()
    try:
        stamp = path.stat().st_mtime_ns
        cached = _FRAME_CACHE.get(str(path))
        if cached and cached[0] == stamp:
            return cached[1].copy()
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        _FRAME_CACHE[str(path)] = (stamp, frame)
        return frame.copy()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Analytics output unreadable: {relative}") from exc


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Serve liveness immediately and hydrate persisted analytics in a worker."""
    enabled = os.getenv("HF_S3_SYNC_ON_STARTUP", "true").strip().lower() in {"1", "true", "yes"}
    if enabled:
        HYDRATION.update(status="starting", started_at=time.time(), completed_at=None, error=None)
        asyncio.create_task(asyncio.to_thread(_hydrate_storage))
    else:
        HYDRATION.update(status="disabled", started_at=None, completed_at=None, error=None)
    yield


def _hydrate_storage() -> None:
    HYDRATION.update(status="hydrating")
    try:
        result = download_analytics(DATA_ROOT)
        HYDRATION.update(status="ready", completed_at=time.time(), error=None)
        logger.info("Analytics hydration completed: %s", result)
    except Exception as exc:
        HYDRATION.update(status="failed", completed_at=time.time(), error=type(exc).__name__)
        logger.exception("Analytics hydration failed; service remains live but not ready")


app = FastAPI(
    title="RetailGrowth Intelligence API",
    version="1.0.0",
    description="Read-only analytics API for the RetailGrowth Streamlit dashboard.",
    lifespan=lifespan,
)

origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=origins != ["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "RetailGrowth Intelligence API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "retailgrowth-fastapi"}


@app.get("/ready")
def readiness() -> dict[str, Any]:
    missing = [item for item in REQUIRED_OUTPUTS if not _path(item).is_file()]
    manifest = _json("reports/hf_analytics_manifest.json") or {}
    files = manifest.get("files", [])
    return {
        "status": "ready" if not missing and files and HYDRATION["status"] in {"ready", "disabled"} else "not_ready",
        "hydration": dict(HYDRATION),
        "missing_outputs": missing,
        "storage": "huggingface" if files and not missing else "local_or_unverified",
        "analytics_files": len(files),
    }


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        route = request.url.path
        with _METRICS_LOCK:
            _METRICS["requests"] += 1
            _METRICS["errors"] += int(status_code >= 500)
            _METRICS["total_latency_ms"] += elapsed
            entry = _METRICS["routes"].setdefault(route, {"requests": 0, "errors": 0, "total_latency_ms": 0.0})
            entry["requests"] += 1
            entry["errors"] += int(status_code >= 500)
            entry["total_latency_ms"] += elapsed
        logger.info("request method=%s path=%s status=%s duration_ms=%.1f", request.method, route, status_code, elapsed)


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Expose process-local request metrics; counters reset on instance restart."""
    with _METRICS_LOCK:
        routes = {}
        for path, values in _METRICS["routes"].items():
            routes[path] = {**values, "average_latency_ms": round(values["total_latency_ms"] / values["requests"], 2)}
        return {
            "status": "ok",
            "hydration": dict(HYDRATION),
            "requests": _METRICS["requests"],
            "errors": _METRICS["errors"],
            "average_latency_ms": round(_METRICS["total_latency_ms"] / _METRICS["requests"], 2) if _METRICS["requests"] else 0.0,
            "routes": routes,
        }


@app.get("/api/v1/overview")
def overview() -> dict[str, Any]:
    eda = _json("reports/eda/eda_summary.json", required=True)
    quality = _json("data/interim/quality_audit.json") or {}
    return {
        "eda": eda,
        "quality": quality,
        "segment_profiles": _records(_frame("reports/segment_profiles.csv")),
        "country_summary": _records(_frame("reports/eda/country_sales_value_not_comparable.csv")),
        "sales_value_note": (
            "Monetary values are source units. Currency is not verified; "
            "do not compare or aggregate across countries."
        ),
    }


@app.get("/api/v1/quality")
def quality() -> dict[str, Any] | None:
    return _json("data/interim/quality_audit.json", required=True)


@app.get("/api/v1/trends")
def trends(country: str | None = None) -> dict[str, Any]:
    frame = _frame("reports/eda/monthly_trends_by_country.csv", required=True)
    if country:
        frame = frame.loc[frame["Country"].astype(str) == country]
    frame = frame.sort_values(["Country", "year_month"])
    return {
        "countries": sorted(frame["Country"].dropna().astype(str).unique().tolist()),
        "data": _records(frame),
    }


@app.get("/api/v1/segments")
def segments() -> dict[str, Any]:
    profiles = _frame("reports/segment_profiles.csv", required=True)
    customers_frame = _frame("data/processed/customer_segments.parquet", required=True)
    return {"profiles": _records(profiles), "customers": int(customers_frame.shape[0])}


@app.get("/api/v1/customers")
def customers(
    q: str | None = None,
    country: str | None = None,
    segment_id: int | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    frame = _frame("data/processed/customer_segments.parquet", required=True)
    if q:
        frame = frame.loc[frame["Customer ID"].astype(str).str.contains(q, case=False, regex=False)]
    if country:
        frame = frame.loc[frame["country"].astype(str) == country]
    if segment_id is not None:
        frame = frame.loc[frame["segment_id"] == segment_id]
    total = len(frame)
    columns = [
        column for column in (
            "Customer ID", "country", "segment_id", "recency_days", "frequency_invoices",
            "monetary_percentile_country", "unique_products", "repeat_purchase_90d",
        ) if column in frame.columns
    ]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "data": _records(frame[columns].iloc[offset:offset + limit]),
    }


@app.get("/api/v1/customers/{customer_id}")
def customer_detail(customer_id: str) -> dict[str, Any]:
    frame = _frame("data/processed/customer_segments.parquet", required=True)
    selected = frame.loc[frame["Customer ID"].astype(str) == customer_id]
    if selected.empty:
        raise HTTPException(status_code=404, detail="Customer not found.")
    return {"customer": _records(selected.tail(1))[0]}


@app.get("/api/v1/models")
def models() -> dict[str, Any]:
    return {
        "evaluation": _json("models/evaluation.json"),
        "rolling_backtest": _json("reports/rolling_backtest.json"),
        "boosted_models": _json("reports/boosted_model_benchmarks.json"),
        "model_validation": _json("reports/model_validation.json"),
    }


@app.get("/api/v1/clv")
def clv() -> dict[str, Any] | None:
    return _json("reports/clv_diagnostics.json")


@app.get("/api/v1/survival")
def survival() -> dict[str, Any]:
    return {
        "diagnostics": _json("reports/survival_diagnostics.json"),
        "curve": _records(_frame("reports/customer_survival_curve.csv", required=True)),
    }


@app.get("/api/v1/cohorts")
def cohorts() -> dict[str, Any]:
    return {
        "summary": _json("reports/cohort_summary.json"),
        "retention": _records(_frame("reports/cohort_retention_long.csv", required=True)),
    }


@app.get("/api/v1/monitoring")
def monitoring() -> dict[str, Any] | None:
    return _json("reports/monitoring_report.json")


@app.get("/api/v1/products")
def products(limit: int = Query(25, ge=1, le=100)) -> dict[str, Any]:
    return {"data": _records(_frame("reports/product_affinity.csv").head(limit))}


@app.get("/api/v1/metadata")
def metadata() -> dict[str, Any]:
    return {
        "project": "RetailGrowth Intelligence",
        "dataset": "UCI Online Retail II",
        "currency_policy": "Unverified source currency; monetary values are not cross-country comparable.",
        "prediction_horizon_days": 90,
        "model_scope": "Observational repeat-purchase prediction; not causal campaign lift.",
        "api_version": "1.0.0",
    }
