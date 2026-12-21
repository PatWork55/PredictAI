"""Contrôle la séparation, les transformations et l'alignement des séquences."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.loader import TRAJECTORY_COLUMNS
from src.preprocessing.pipeline import (
    PreprocessingConfig,
    add_rul,
    prepare_data,
    save_prepared_data,
    split_engine_ids,
)
from src.preprocessing.sequences import create_windows


@pytest.fixture
def trajectories():
    """Crée six trajectoires de longueurs et de niveaux différents."""
    rows = []
    for engine in range(1, 7):
        for cycle in range(1, engine + 8):
            row = dict.fromkeys(TRAJECTORY_COLUMNS, 1)
            row.update(
                engine_id=engine,
                cycle=cycle,
                sensor_2=100 * engine + cycle,
                sensor_6=21.60 + 0.01 * (cycle % 2),
                setting_1=engine + cycle,
            )
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def config():
    return PreprocessingConfig(validation_engines=2, window_size=3, stride=2)


def test_split_and_scaler_use_training_engines_only(trajectories, config):
    train_ids, validation_ids = split_engine_ids(trajectories, 2, 42)
    assert (len(train_ids), len(validation_ids)) == (4, 2)
    assert not set(train_ids) & set(validation_ids)
    assert set(train_ids) | set(validation_ids) == set(trajectories.engine_id)
    assert split_engine_ids(trajectories.iloc[::-1], 2, 42) == (train_ids, validation_ids)

    # La validation seule fait varier le capteur 1 et déplace le niveau du capteur 2.
    validation_mask = trajectories.engine_id.isin(validation_ids)
    trajectories.loc[validation_mask, "sensor_1"] = 2
    trajectories.loc[validation_mask, "sensor_2"] += 5000
    data = prepare_data(trajectories, config)
    assert data.features == ("sensor_2", "sensor_6")
    assert "sensor_1" in data.constants
    train_features = trajectories.loc[~validation_mask, list(data.features)]
    np.testing.assert_allclose(data.scaler.mean_, train_features.mean())
    np.testing.assert_allclose(data.scaler.scale_, train_features.std(ddof=0))
    assert data.scaling_stats.loc["sensor_2", "validation_mean"] > 10


def test_each_window_matches_its_engine_cycles_and_target(trajectories, config):
    data = prepare_data(trajectories.iloc[::-1], config)
    for sequences, ids in ((data.train, data.train_ids), (data.validation, data.validation_ids)):
        assert set(sequences.metadata.engine_id) == set(ids)
        assert sequences.X.shape == (len(sequences.y), 3, 2)
        assert len(sequences.y) == sum(
            len(range(0, len(group) - 2, 2))
            for _, group in trajectories[trajectories.engine_id.isin(ids)].groupby("engine_id")
        )
        assert np.isfinite(sequences.X).all() and np.isfinite(sequences.y).all()
        for index, row in enumerate(sequences.metadata.itertuples(index=False)):
            engine = trajectories[trajectories.engine_id.eq(row.engine_id)]
            expected = engine[engine.cycle.between(row.first_cycle, row.last_cycle)]
            assert row.last_cycle - row.first_cycle == 2
            assert (row.first_cycle - 1) % config.stride == 0
            np.testing.assert_allclose(
                sequences.X[index], data.scaler.transform(expected[list(data.features)]), atol=1e-6
            )
            assert (
                sequences.y[index]
                == row.rul_target
                == row.rul_raw
                == engine.cycle.max() - row.last_cycle
            )


def test_truncated_windows_are_reproducible_and_end_before_failure(trajectories, config):
    data = prepare_data(trajectories, config)
    truncated = data.validation_truncated
    repeated = prepare_data(trajectories.iloc[::-1], config).validation_truncated
    pd.testing.assert_frame_equal(truncated.metadata, repeated.metadata)
    np.testing.assert_array_equal(truncated.X, repeated.X)
    assert truncated.X.shape == (2, 3, 2)
    assert tuple(truncated.metadata.engine_id) == data.validation_ids
    for X, y, row in zip(truncated.X, truncated.y, truncated.metadata.itertuples(index=False)):
        engine = trajectories[trajectories.engine_id.eq(row.engine_id)]
        prefix = engine[engine.cycle.le(row.last_cycle)]
        expected = prefix.tail(config.window_size)
        assert row.first_cycle == expected.cycle.min()
        assert 0 < y == engine.cycle.max() - row.last_cycle
        np.testing.assert_allclose(
            X, data.scaler.transform(expected[list(data.features)]), atol=1e-6
        )


def test_cap_preserves_raw_rul_and_feature_order(trajectories):
    config = PreprocessingConfig(
        validation_engines=2,
        window_size=3,
        rul_cap=2,
        feature_candidates=("sensor_6", "setting_1", "sensor_1"),
    )
    data = prepare_data(trajectories, config)
    assert data.features == ("sensor_6", "setting_1")
    rows = add_rul(trajectories, config.rul_cap)
    assert rows.rul_raw.max() > 2
    assert (rows.rul_target == rows.rul_raw.clip(upper=2)).all()
    for sequences in (data.train, data.validation, data.validation_truncated):
        np.testing.assert_array_equal(sequences.y, sequences.metadata.rul_raw.clip(upper=2))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_pipeline_rejects_nonfinite_inputs(trajectories, config, invalid):
    trajectories["sensor_2"] = trajectories["sensor_2"].astype(float)
    trajectories.loc[0, "sensor_2"] = invalid
    with pytest.raises(ValueError, match="non finie"):
        prepare_data(trajectories, config)


def test_windows_reject_gaps_and_handle_short_trajectories(trajectories):
    prepared = add_rul(trajectories[trajectories.engine_id.eq(1)])
    with pytest.raises(ValueError, match="consécutifs"):
        create_windows(prepared[prepared.cycle.ne(2)], ("sensor_2",), 3)
    empty = create_windows(prepared, ("sensor_2",), 30)
    assert empty.X.shape == (0, 30, 1)
    assert empty.y.shape == (0,)


def test_saved_artifacts_preserve_splits_features_scaler_and_arrays(trajectories, config, tmp_path):
    data = prepare_data(trajectories, config)
    paths = save_prepared_data(data, config, tmp_path)
    assert len(paths) == 5
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["train_engine_ids"] == list(data.train_ids)
    assert manifest["validation_engine_ids"] == list(data.validation_ids)
    assert manifest["features"] == list(data.features)
    scaler = joblib.load(tmp_path / "scaler.joblib")
    assert tuple(scaler.feature_names_in_) == data.features
    np.testing.assert_array_equal(scaler.mean_, data.scaler.mean_)
    for name, info in manifest["datasets"].items():
        sequences = getattr(data, name)
        with np.load(tmp_path / info["file"]) as saved:
            np.testing.assert_array_equal(saved["X"], sequences.X)
            np.testing.assert_array_equal(saved["y"], sequences.y)
            for column in manifest["metadata_columns"]:
                np.testing.assert_array_equal(saved[column], sequences.metadata[column])
