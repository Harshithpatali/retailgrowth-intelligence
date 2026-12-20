import pandas as pd
from fastapi.testclient import TestClient

from retailgrowth import api


def client_at(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("HF_S3_SYNC_ON_STARTUP", "false")
    return TestClient(api.app)


def test_health_and_metadata(tmp_path, monkeypatch):
    with client_at(tmp_path, monkeypatch) as client:
        assert client.get("/health").json()["status"] == "ok"
        body = client.get("/api/v1/metadata").json()
        assert body["prediction_horizon_days"] == 90
        assert "not causal" in body["model_scope"]


def test_readiness_not_ready_without_files(tmp_path, monkeypatch):
    with client_at(tmp_path, monkeypatch) as client:
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "not_ready"


def test_customer_routes_keep_contract(tmp_path, monkeypatch):
    path = tmp_path / "data/processed/customer_segments.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame([{
        "Customer ID": 123,
        "country": "UK",
        "segment_id": 1,
        "recency_days": 4,
        "frequency_invoices": 3,
        "monetary_percentile_country": 0.8,
        "unique_products": 5,
        "repeat_purchase_90d": 1,
    }]).to_parquet(path, index=False)

    with client_at(tmp_path, monkeypatch) as client:
        assert client.get("/api/v1/customers", params={"country": "UK"}).json()["total"] == 1
        assert client.get("/api/v1/customers/123").json()["customer"]["country"] == "UK"
        assert client.get("/api/v1/customers/999").status_code == 404


def test_products_limit_validation(tmp_path, monkeypatch):
    with client_at(tmp_path, monkeypatch) as client:
        assert client.get("/api/v1/products?limit=101").status_code == 422


def test_overview_requires_eda(tmp_path, monkeypatch):
    with client_at(tmp_path, monkeypatch) as client:
        assert client.get("/api/v1/overview").status_code == 503


def test_readiness_requires_all_required_outputs(tmp_path, monkeypatch):
    manifest = tmp_path / "reports/hf_analytics_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"files":[{"path":"reports/a.csv"}]}', encoding="utf-8")
    with client_at(tmp_path, monkeypatch) as client:
        payload = client.get("/ready").json()
        assert payload["status"] == "not_ready"
        assert "models/evaluation.json" in payload["missing_outputs"]


def test_api_refuses_paths_outside_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path)
    from fastapi import HTTPException

    try:
        api._path("../outside.json")
    except HTTPException as exc:
        assert exc.status_code == 400
    else:
        raise AssertionError("Path traversal should be rejected.")


def test_metrics_exposes_request_counts_and_route_latency(tmp_path, monkeypatch):
    with client_at(tmp_path, monkeypatch) as client:
        client.get("/health")
        response = client.get("/metrics")
        assert response.status_code == 200
        payload = response.json()
        assert payload["requests"] >= 1
        assert "/health" in payload["routes"]
        assert payload["routes"]["/health"]["average_latency_ms"] >= 0
        assert payload["hydration"]["status"] == "disabled"


def test_liveness_does_not_require_analytics_files(tmp_path, monkeypatch):
    with client_at(tmp_path, monkeypatch) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["status"] == "not_ready"
