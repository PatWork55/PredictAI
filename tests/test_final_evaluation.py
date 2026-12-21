"""Contrôle l'alignement du test officiel et le bootstrap par moteur."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.evaluation.final_evaluation import bootstrap_intervals, prepare_test_windows


def test_last_windows_use_frozen_scaler_and_align_rul_by_engine():
    frame = pd.DataFrame(
        {
            "engine_id": [2, 1, 2, 1, 1, 2],
            "cycle": [3, 2, 1, 3, 1, 2],
            "sensor_2": [900, 110, 700, 120, 100, 800],
        }
    )
    rul = pd.Series([7, 42], index=[2, 1])
    scaler = StandardScaler().fit(pd.DataFrame({"sensor_2": [10, 30]}))
    X, y, metadata = prepare_test_windows(frame, rul, scaler, ["sensor_2"], 2)
    assert X.shape == (2, 2, 1) and X.dtype == np.float32
    np.testing.assert_array_equal(X[:, :, 0], [[9, 10], [78, 88]])
    np.testing.assert_array_equal(y, [42, 7])
    assert metadata.to_numpy().tolist() == [[1, 2, 3], [2, 2, 3]]
    np.testing.assert_array_equal(scaler.mean_, [20])


def test_short_engine_and_missing_rul_are_reported():
    frame = pd.DataFrame({"engine_id": [1], "cycle": [1], "sensor_2": [10]})
    with pytest.raises(ValueError, match=r"moins de 30 cycles.*1: 1"):
        prepare_test_windows(frame, pd.Series([7], index=[1]), None, ["sensor_2"], 30)
    with pytest.raises(ValueError, match="identifiants"):
        prepare_test_windows(frame, pd.Series([7], index=[2]), None, ["sensor_2"], 30)


def test_bootstrap_uses_paired_observations_and_percentile_bounds():
    draws = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    results = bootstrap_intervals([-2, 6], draws)
    expected_mae = np.quantile([2, 6, 4, 4], [0.025, 0.975])
    expected_rmse = np.quantile([2, 6, np.sqrt(20), np.sqrt(20)], [0.025, 0.975])
    np.testing.assert_allclose([results["mae_ci_low"], results["mae_ci_high"]], expected_mae)
    np.testing.assert_allclose([results["rmse_ci_low"], results["rmse_ci_high"]], expected_rmse)
