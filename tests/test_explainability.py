"""Vérifie les permutations par trajectoire et les gradients intégrés."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.evaluation.explainability import integrated_gradients, permutation_importance


def test_permutations_preserve_entire_sensor_series_and_are_repeatable():
    X = np.arange(24, dtype=float).reshape(4, 3, 2)
    original = X.copy()
    known_series = [{tuple(window[:, channel]) for window in X} for channel in range(X.shape[2])]

    def predict(windows):
        for channel, series in enumerate(known_series):
            assert {tuple(window[:, channel]) for window in windows} == series
        return windows[:, -1, 0]

    y = X[:, -1, 0].copy()
    baseline, changes = permutation_importance(X, y, predict, repeats=10)
    repeated_baseline, repeated = permutation_importance(X, y, predict, repeats=10)
    assert baseline == repeated_baseline == 0
    assert (changes[:, 0] > 0).any()
    np.testing.assert_array_equal(changes[:, 1], 0)
    np.testing.assert_array_equal(changes, repeated)
    np.testing.assert_array_equal(X, original)


def test_integrated_gradients_are_exact_for_affine_predictions():
    X = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    weights = torch.tensor([2.0, 0.0, -3.0])

    def predict(windows):
        return (windows * weights).sum(dim=(1, 2)) + 7

    attribution = integrated_gradients(predict, X, steps=8)
    torch.testing.assert_close(attribution, X * weights)
    torch.testing.assert_close(
        attribution.sum(dim=(1, 2)), predict(X) - predict(torch.zeros_like(X))
    )
