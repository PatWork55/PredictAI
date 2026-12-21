"""Contrôle les trajectoires et les cibles officielles de C-MAPSS."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Rend l'import possible lors de l'exécution directe du script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import RAW_DIR, SUBSETS, data_path, load_rul, load_test, load_train


def check_trajectory(frame: pd.DataFrame) -> int:
    """Vérifie les identifiants et la succession des cycles dans le fichier."""
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Mesures manquantes ou infinies.")
    identifiers = np.sort(frame["engine_id"].unique())
    if not np.array_equal(identifiers, np.arange(1, len(identifiers) + 1)):
        raise ValueError("Les identifiants doivent être des entiers consécutifs à partir de 1.")
    if frame.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Couple moteur/cycle en double.")
    expected_cycles = frame.groupby("engine_id", sort=False).cumcount() + 1
    if not frame["cycle"].eq(expected_cycles).all():
        raise ValueError(
            "Les cycles de chaque moteur doivent se suivre dans l'ordre à partir de 1."
        )
    return len(identifiers)


def validate_subset(subset: str, data_dir: Path) -> str:
    """Retourne les dimensions observées après les contrôles."""
    missing = [
        path.name
        for prefix in ("train", "test", "RUL")
        if not (path := data_path(prefix, subset, data_dir)).is_file()
    ]
    if missing:
        raise ValueError(f"Fichiers absents : {', '.join(missing)}.")

    train = load_train(subset, data_dir)
    test = load_test(subset, data_dir)
    rul = load_rul(subset, data_dir)
    train_engines = check_trajectory(train)
    test_engines = check_trajectory(test)
    if not np.isfinite(rul).all() or not (rul.ge(0) & rul.mod(1).eq(0)).all():
        raise ValueError("Les RUL doivent être des nombres entiers de cycles, positifs ou nuls.")
    if len(rul) != test_engines:
        raise ValueError(f"{len(rul)} valeurs RUL pour {test_engines} moteurs de test.")
    if subset == "FD001" and (
        train.shape != (20631, 26)
        or test.shape != (13096, 26)
        or train_engines != 100
        or test_engines != 100
        or len(rul) != 100
    ):
        raise ValueError(
            f"Dimensions FD001 inattendues : entraînement {train.shape}, {train_engines} moteurs ; "
            f"test {test.shape}, {test_engines} moteurs ; RUL {len(rul)}."
        )
    return (
        f"entraînement {train.shape[0]} × {train.shape[1]} ({train_engines} moteurs) | "
        f"test {test.shape[0]} × {test.shape[1]} ({test_engines} moteurs) | "
        f"RUL {len(rul)} valeurs"
    )


def main() -> int:
    """Affiche un résultat pour chacun des quatre sous-ensembles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    failed = False
    for subset in SUBSETS:
        try:
            print(f"{subset} — OK — {validate_subset(subset, args.data_dir)}")
        except (OSError, ValueError) as error:
            print(f"{subset} — ÉCHEC — {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
