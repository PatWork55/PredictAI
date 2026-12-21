"""Vérifie le format de lecture avec des fichiers unitaires temporaires."""

import pandas as pd
import pytest

from src.data.loader import SUBSETS, load_rul, load_test, load_train


@pytest.mark.parametrize("subset", SUBSETS)
def test_load_subset(subset, tmp_path):
    """Lit les trois fichiers d'un sous-ensemble et conserve leurs valeurs."""
    values = "  ".join(["1", "2"] + ["0.25"] * 24)
    for prefix in ("train", "test"):
        (tmp_path / f"{prefix}_{subset}.txt").write_text(f"  {values}   \n")
    (tmp_path / f"RUL_{subset}.txt").write_text(" 15  \n 0\n")

    for load in (load_train, load_test):
        frame = load(subset, tmp_path)
        assert frame.shape == (1, 26)
        assert frame.columns.tolist() == [
            "engine_id",
            "cycle",
            "setting_1",
            "setting_2",
            "setting_3",
            *[f"sensor_{number}" for number in range(1, 22)],
        ]
        assert frame.iloc[0, :2].tolist() == [1, 2]
        assert frame.at[0, "sensor_21"] == 0.25

    expected = pd.Series([15, 0], index=pd.RangeIndex(1, 3, name="engine_id"), name="rul")
    pd.testing.assert_series_equal(load_rul(subset, tmp_path), expected)


def test_wrong_column_count(tmp_path):
    """Signale une trajectoire dont le nombre de colonnes est incorrect."""
    (tmp_path / "train_FD001.txt").write_text(" ".join(["1"] * 27))
    with pytest.raises(ValueError, match="27 colonnes, 26 attendues"):
        load_train("FD001", tmp_path)


def test_unknown_subset(tmp_path):
    """Refuse un identifiant de sous-ensemble hors de la liste NASA."""
    with pytest.raises(ValueError, match="Sous-ensemble inconnu"):
        load_test("FD005", tmp_path)


def test_missing_file(tmp_path):
    """Signale explicitement l'absence du fichier demandé."""
    with pytest.raises(FileNotFoundError):
        load_rul("FD001", tmp_path)
