"""Charge les fichiers texte originaux du jeu NASA C-MAPSS."""

import os
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / Path(os.environ.get("PREDICTAI_DATA_DIR", "data/raw"))
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
TRAJECTORY_COLUMNS = [
    "engine_id",
    "cycle",
    *(f"setting_{number}" for number in range(1, 4)),
    *(f"sensor_{number}" for number in range(1, 22)),
]


def data_path(prefix: str, subset: str, data_dir: Path) -> Path:
    """Construit le chemin d'un fichier pour un sous-ensemble officiel."""
    if subset not in SUBSETS:
        raise ValueError(f"Sous-ensemble inconnu : {subset}. Choisir parmi {SUBSETS}.")
    return Path(data_dir) / f"{prefix}_{subset}.txt"


def _read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    # Les espaces de fin de ligne ne représentent pas des colonnes.
    # La lecture sans noms empêche pandas de déduire un index implicite.
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(columns):
        raise ValueError(f"{path.name} : {frame.shape[1]} colonnes, {len(columns)} attendues.")
    frame.columns = columns
    return frame.apply(pd.to_numeric)


def load_train(subset: str, data_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge les trajectoires d'entraînement jusqu'à la panne simulée."""
    return _read_table(data_path("train", subset, data_dir), TRAJECTORY_COLUMNS)


def load_test(subset: str, data_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge les trajectoires de test interrompues avant la panne simulée."""
    return _read_table(data_path("test", subset, data_dir), TRAJECTORY_COLUMNS)


def load_rul(subset: str, data_dir: Path = RAW_DIR) -> pd.Series:
    """Charge le nombre de cycles restants pour chaque moteur de test."""
    rul = _read_table(data_path("RUL", subset, data_dir), ["rul"])["rul"]
    # Le vecteur NASA est donné dans l'ordre des identifiants de moteurs.
    rul.index = pd.RangeIndex(1, len(rul) + 1, name="engine_id")
    return rul
