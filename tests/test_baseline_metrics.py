"""Vérifie les scores exacts et l'asymétrie de la pénalité NASA."""

import numpy as np
import pytest

from src.evaluation.metrics import nasa_score, regression_metrics


def test_perfect_prediction():
    assert regression_metrics([10, 20], [10, 20]) == {
        "mae": 0.0,
        "rmse": 0.0,
        "r2": 1.0,
        "nasa_score": 0.0,
    }


def test_metrics_and_sum_of_asymmetric_penalties():
    actual = [20, 30, 40]
    predicted = [7, 40, 40]
    scores = regression_metrics(actual, predicted)
    assert scores["mae"] == pytest.approx(23 / 3)
    assert scores["rmse"] == pytest.approx(np.sqrt(269 / 3))
    assert scores["r2"] == pytest.approx(1 - 269 / 200)
    assert scores["nasa_score"] == pytest.approx(2 * np.expm1(1))
    assert nasa_score([20], [30]) > nasa_score([20], [10])


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([10, 20], [10]),
        ([[10], [20]], [10, 20]),
        ([], []),
        ([10, np.nan], [10, 20]),
        ([10, 20], [10, np.inf]),
    ],
)
def test_invalid_metrics_inputs(actual, predicted):
    for metric in (nasa_score, regression_metrics):
        with pytest.raises(ValueError):
            metric(actual, predicted)
