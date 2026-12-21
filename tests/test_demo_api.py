"""Contrats HTTP et comparaison avec l'inférence directe du MLP figé."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from api.main import create_app
from dashboard.simulation import build_payload
from src.data.loader import load_test


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as instance:
        yield instance


@pytest.fixture
def payload(client):
    model = client.get("/model").json()
    frame = load_test("FD001").query("engine_id == 78")
    return build_payload(frame, 40, model["sensors"])


def test_metadata_endpoints(client):
    assert client.get("/health").json() == {"status": "ok", "model_ready": True}
    model = client.get("/model").json()
    assert model["architecture"] == "MLP" and model["parameters"] == 66_049
    assert model["input_shape"] == [30, 15]
    assert len(model["sensors"]) == 15
    assert model["test_metrics"]["engines"] == 100
    assert model["version"].startswith("fd001-mlp-")


def test_api_matches_model_and_accepts_reordered_named_sensors(client, payload):
    predictor = client.app.state.predictor
    direct = predictor.predict([row["sensors"] for row in payload["cycles"]])
    normal = client.post("/predict", json=payload)
    assert normal.status_code == 200
    assert normal.json()["rul_cycles"] == pytest.approx(direct, abs=1e-6)
    assert normal.json()["last_cycle"] == 40
    for row in payload["cycles"]:
        row["sensors"] = dict(reversed(list(row["sensors"].items())))
    assert client.post("/predict", json=payload).json() == normal.json()


@pytest.mark.parametrize(
    "kind",
    [
        "short",
        "future",
        "gap",
        "duplicate",
        "missing_sensor",
        "extra_sensor",
        "text",
        "nan",
        "infinity",
        "target",
    ],
)
def test_invalid_requests(client, payload, kind):
    row = payload["cycles"][3]
    sensor = next(iter(row["sensors"]))
    if kind == "short":
        payload["cycles"].pop()
    elif kind == "future":
        payload["cycles"].append({**payload["cycles"][-1], "cycle": 41})
    elif kind == "gap":
        row["cycle"] += 2
    elif kind == "duplicate":
        row["cycle"] = payload["cycles"][2]["cycle"]
    elif kind == "missing_sensor":
        row["sensors"].pop(sensor)
    elif kind == "extra_sensor":
        row["sensors"]["sensor_1"] = 1.0
    elif kind == "text":
        row["sensors"][sensor] = "123.4"
    elif kind == "nan":
        row["sensors"][sensor] = float("nan")
    elif kind == "infinity":
        row["sensors"][sensor] = float("inf")
    elif kind == "target":
        payload["rul_true"] = 123
    response = client.post(
        "/predict", content=json.dumps(payload), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_missing_artifact_exposes_degraded_service(tmp_path, payload):
    with TestClient(create_app(tmp_path)) as client:
        for response in (
            client.get("/health"),
            client.get("/model"),
            client.post("/predict", json=payload),
        ):
            assert response.status_code == 503
        assert client.get("/health").json()["model_ready"] is False
