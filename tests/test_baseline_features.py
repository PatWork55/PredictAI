"""Vérifie les axes et l'ordre des caractéristiques des fenêtres."""

import numpy as np
import pytest

from src.models.features import build_features


def test_last_observation():
    windows = np.arange(2 * 30 * 15).reshape(2, 30, 15)
    result = build_features(windows, "last")
    assert result.shape == (2, 15)
    np.testing.assert_array_equal(result, windows[:, 29, :])


def test_temporal_features_compute_statistics_per_window_and_sensor():
    windows = np.array([[[1, 8], [2, 8], [3, 5]], [[20, 2], [20, 4], [20, 6]]])
    expected = [
        [3, 5, 2, 7, np.sqrt(2 / 3), np.sqrt(2), 2, -3],
        [20, 6, 20, 4, 0, np.sqrt(8 / 3), 0, 4],
    ]
    np.testing.assert_allclose(build_features(windows, "temporal"), expected)
    assert build_features(np.zeros((2, 30, 15)), "temporal").shape == (2, 60)


@pytest.mark.parametrize("shape", [(3, 2), (3, 0, 2), (3, 2, 0)])
def test_invalid_window_shape(shape):
    with pytest.raises(ValueError, match="Format attendu"):
        build_features(np.zeros(shape), "temporal")


def test_unknown_representation():
    with pytest.raises(ValueError, match="inconnue"):
        build_features(np.zeros((2, 30, 15)), "unknown")
