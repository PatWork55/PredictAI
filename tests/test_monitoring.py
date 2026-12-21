"""Tests des métriques HTTP et des fichiers de supervision versionnés."""

import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("prometheus_client")
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from api.main import create_app
from src.data.loader import load_test


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def monitoring_client():
    with TestClient(create_app()) as client:
        yield client


def _sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels or None) or 0


def test_metrics_endpoint_reports_http_inference_and_process(monitoring_client):
    client = monitoring_client
    model = client.get("/model").json()
    sensors = model["sensors"]
    history = load_test("FD001").query("engine_id == 78").tail(30)
    payload = {
        "cycles": [
            {
                "cycle": int(row["cycle"]),
                "sensors": {sensor: float(row[sensor]) for sensor in sensors},
            }
            for _, row in history.iterrows()
        ]
    }

    http_before = _sample(
        "predictai_http_requests_total", method="GET", route="/health", status="200"
    )
    prediction_success_before = _sample("predictai_predictions_total", result="success")
    prediction_error_before = _sample("predictai_predictions_total", result="error")
    inference_before = _sample("predictai_model_inference_duration_seconds_count")
    prediction_http_error_before = _sample(
        "predictai_http_requests_total", method="POST", route="/predict", status="422"
    )
    prediction_http_duration_before = _sample(
        "predictai_http_request_duration_seconds_count", method="POST", route="/predict"
    )
    client.get("/health")
    assert client.post("/predict", json=payload).status_code == 200

    invalid_payload = {"cycles": [dict(payload["cycles"][0])] * 30}
    invalid_payload["cycles"][0]["sensors"].pop(sensors[0])
    assert client.post("/predict", json=invalid_payload).status_code == 422

    http_after = _sample(
        "predictai_http_requests_total", method="GET", route="/health", status="200"
    )
    assert http_after == http_before + 1
    assert _sample("predictai_predictions_total", result="success") == prediction_success_before + 1
    assert _sample("predictai_predictions_total", result="error") == prediction_error_before + 1
    assert _sample("predictai_model_inference_duration_seconds_count") == inference_before + 1
    assert (
        _sample("predictai_http_requests_total", method="POST", route="/predict", status="422")
        == prediction_http_error_before + 1
    )
    assert (
        _sample("predictai_http_request_duration_seconds_count", method="POST", route="/predict")
        == prediction_http_duration_before + 2
    )
    assert (
        _sample("predictai_http_request_duration_seconds_count", method="GET", route="/health") >= 1
    )

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "predictai_http_requests_total" in response.text
    assert "predictai_model_inference_duration_seconds" in response.text
    assert "predictai_api_model_ready 1.0" in response.text
    assert "process_cpu_seconds_total" in response.text
    assert "process_resident_memory_bytes" in response.text


def test_monitoring_compose_prometheus_and_grafana_configs_are_valid():
    with (ROOT / "compose.yaml").open(encoding="utf-8") as stream:
        compose = yaml.safe_load(stream)
    services = compose["services"]
    assert services["mlflow"]["profiles"] == ["mlops"]
    assert services["prometheus"]["profiles"] == ["monitoring"]
    assert services["grafana"]["profiles"] == ["monitoring"]
    assert services["prometheus"]["image"] == "prom/prometheus:v3.17.0"
    assert services["grafana"]["image"] == "grafana/grafana:13.4.0"
    assert "127.0.0.1" in services["prometheus"]["ports"][0]
    assert "127.0.0.1" in services["grafana"]["ports"][0]

    prometheus_path = ROOT / "monitoring/prometheus/prometheus.yml"
    with prometheus_path.open(encoding="utf-8") as stream:
        prometheus = yaml.safe_load(stream)
    assert prometheus["global"]["scrape_interval"] == "15s"
    assert prometheus["scrape_configs"][0]["static_configs"][0]["targets"] == ["api:8000"]
    with (ROOT / "monitoring/prometheus/alerts.yml").open(encoding="utf-8") as stream:
        alerts = yaml.safe_load(stream)
    names = {rule["alert"] for group in alerts["groups"] for rule in group["rules"]}
    assert names == {
        "PredictAIAPIDisponible",
        "PredictAIErreursHTTPElevees",
        "PredictAILatenceP95Elevee",
    }

    dashboard = json.loads(
        (ROOT / "monitoring/grafana/dashboards/predictai-overview.json").read_text(encoding="utf-8")
    )
    assert dashboard["uid"] == "predictai-monitoring"
    assert len(dashboard["panels"]) >= 8
    assert all(panel.get("title") and panel.get("description") for panel in dashboard["panels"])
