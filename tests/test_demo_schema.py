"""Vérifie le contrat de prédiction indépendamment du serveur HTTP."""

import pytest

pydantic = pytest.importorskip("pydantic")
if not hasattr(pydantic, "field_validator"):
    pytest.skip("Les schémas de l’API utilisent Pydantic 2.", allow_module_level=True)

from api.schemas import PredictionRequest


@pytest.fixture
def payload():
    return {
        "cycles": [
            {"cycle": index, "sensors": {"sensor_4": 42, "sensor_7": 1.5}}
            for index in range(71, 101)
        ]
    }


def test_named_values_and_integer_measurements_are_valid(payload):
    request = PredictionRequest.model_validate(payload)
    values = request.measurements(("sensor_7", "sensor_4"))
    assert values[0] == {"sensor_4": 42.0, "sensor_7": 1.5}
    with pytest.raises(ValueError, match="sensor_8"):
        request.measurements(("sensor_8", "sensor_4"))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "42", True])
def test_sensors_require_finite_numbers(payload, value):
    payload["cycles"][0]["sensors"]["sensor_4"] = value
    with pytest.raises(pydantic.ValidationError):
        PredictionRequest.model_validate(payload)


def test_rejects_nonconsecutive_cycles_and_future_target(payload):
    payload["cycles"][3]["cycle"] += 1
    with pytest.raises(pydantic.ValidationError, match="consécutifs"):
        PredictionRequest.model_validate(payload)
    payload["cycles"][3]["cycle"] -= 1
    payload["rul_true"] = 100
    with pytest.raises(pydantic.ValidationError, match="rul_true"):
        PredictionRequest.model_validate(payload)
