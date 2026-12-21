"""Contrôle l'inférence réelle chargée et les frontières temporelles de la simulation."""

import numpy as np
import pandas as pd
import pytest
import torch

from api.inference import ARTIFACTS, Predictor
from dashboard.simulation import build_payload


@pytest.fixture(scope="module")
def predictor():
    torch.set_num_threads(1)
    return Predictor.load(ARTIFACTS)


def test_checkpoint_inference_matches_frozen_test_predictions(predictor):
    from src.data.loader import load_test

    trajectory = load_test("FD001").query("engine_id == 78")
    cycle = int(trajectory.cycle.max())
    payload = build_payload(trajectory, cycle, list(predictor.sensors))
    estimate = predictor.predict([row["sensors"] for row in payload["cycles"]])
    recorded = pd.read_csv(ARTIFACTS / "fd001_final_evaluation" / "predictions.csv")
    expected = recorded.query("engine_id == 78 and model == 'mlp'").iloc[0].prediction
    assert estimate == pytest.approx(expected, abs=1e-4)
    assert not predictor.model.training
    assert predictor.info["input_shape"] == [30, 15]


def test_simulation_excludes_future_cycles_and_ground_truth():
    frame = pd.DataFrame(
        {
            "cycle": np.arange(1, 42),
            "sensor_4": np.arange(101, 142),
            "engine_id": 7,
            "rul_real": np.arange(80, 39, -1),
        }
    )
    first = build_payload(frame, 35, ["sensor_4"])
    changed = frame.copy()
    changed.loc[changed.cycle.gt(35), "sensor_4"] = -999
    changed["rul_real"] = -1
    assert build_payload(changed, 35, ["sensor_4"]) == first
    assert [row["cycle"] for row in first["cycles"]] == list(range(6, 36))
    assert set(first) == {"cycles"}
    assert all(set(row) == {"cycle", "sensors"} for row in first["cycles"])
    with pytest.raises(ValueError, match="consécutifs"):
        build_payload(frame.loc[frame.cycle.ne(11)], 35, ["sensor_4"])


def test_reloading_requires_artefacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor.load(tmp_path)


def test_prediction_clips_after_inverse_transform(predictor):
    from dataclasses import replace

    class NegativeEstimate(torch.nn.Module):
        def forward(self, X):
            assert torch.is_inference_mode_enabled()
            assert X.shape == (1, 30, 15)
            return X.new_full((1,), -5.0)

    raw = dict(zip(predictor.sensors, predictor.scaler.mean_.tolist()))
    negative = replace(predictor, model=NegativeEstimate().eval())
    assert negative.target_mean - 5 * negative.target_scale < 0
    assert negative.predict([raw] * 30) == 0
