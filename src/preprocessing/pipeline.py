"""Prépare l'entraînement et la validation à partir des trajectoires FD001."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.loader import TRAJECTORY_COLUMNS, load_train
from src.preprocessing.sequences import (
    METADATA_COLUMNS,
    Sequences,
    create_truncated_windows,
    create_windows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "fd001_preprocessing.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "fd001_preprocessing"
MEASUREMENT_COLUMNS = tuple(TRAJECTORY_COLUMNS[2:])
SENSOR_COLUMNS = tuple(TRAJECTORY_COLUMNS[5:])


@dataclass(frozen=True)
class PreprocessingConfig:
    seed: int = 42
    validation_engines: int = 20
    window_size: int = 30
    stride: int = 1
    rul_cap: int | None = None
    feature_candidates: tuple[str, ...] | None = None

    def __post_init__(self):
        minimums = {"seed": 0, "validation_engines": 1, "window_size": 1, "stride": 1}
        if self.rul_cap is not None:
            minimums["rul_cap"] = 0
        for name, minimum in minimums.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} doit être un entier supérieur ou égal à {minimum}.")
        if self.feature_candidates is not None:
            candidates = tuple(self.feature_candidates)
            if not candidates or len(candidates) != len(set(candidates)):
                raise ValueError(
                    "La liste des variables candidates doit être non vide et sans doublon."
                )
            if not set(candidates).issubset(MEASUREMENT_COLUMNS):
                raise ValueError("Seuls les capteurs et paramètres peuvent être candidats.")
            object.__setattr__(self, "feature_candidates", candidates)

    @classmethod
    def from_json(cls, path: Path):
        """Charge une configuration et vérifie ses paramètres."""
        with path.open(encoding="utf-8") as file:
            return cls(**json.load(file))


@dataclass
class PreparedData:
    train_ids: tuple[int, ...]
    validation_ids: tuple[int, ...]
    features: tuple[str, ...]
    constants: tuple[str, ...]
    scaler: StandardScaler
    train: Sequences
    validation: Sequences
    validation_truncated: Sequences
    scaling_stats: pd.DataFrame


def split_engine_ids(
    frame: pd.DataFrame, validation_engines: int, seed: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Tire des identifiants distincts et rend le résultat indépendant de l'ordre des lignes."""
    ids = sorted(map(int, frame["engine_id"].unique()))
    if not 0 < validation_engines < len(ids):
        raise ValueError("La séparation doit laisser au moins un moteur dans chaque ensemble.")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids).tolist()
    return tuple(sorted(shuffled[validation_engines:])), tuple(
        sorted(shuffled[:validation_engines])
    )


def add_rul(frame: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Conserve la RUL brute et calcule une cible éventuellement plafonnée."""
    result = frame.copy()
    last_cycle = result.groupby("engine_id")["cycle"].transform("max")
    result["rul_raw"] = last_cycle - result["cycle"]
    result["rul_target"] = result["rul_raw"].clip(upper=cap)
    return result


def prepare_data(frame: pd.DataFrame, config: PreprocessingConfig) -> PreparedData:
    """Sépare les moteurs, ajuste les transformations et produit les trois jeux."""
    values = frame[TRAJECTORY_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Les trajectoires contiennent une valeur manquante ou non finie.")
    if not np.equal(values[:, :2], np.floor(values[:, :2])).all() or (values[:, :2] < 1).any():
        raise ValueError("Les identifiants et cycles doivent être des entiers positifs.")
    ordered = frame.sort_values(["engine_id", "cycle"])
    expected_cycles = ordered.groupby("engine_id").cumcount() + 1
    if not ordered["cycle"].eq(expected_cycles).all():
        raise ValueError("Chaque moteur doit couvrir les cycles depuis 1 sans doublon ni trou.")

    train_ids, validation_ids = split_engine_ids(frame, config.validation_engines, config.seed)
    train = add_rul(ordered[ordered["engine_id"].isin(train_ids)], config.rul_cap)
    validation = add_rul(ordered[ordered["engine_id"].isin(validation_ids)], config.rul_cap)

    distinct = train[list(MEASUREMENT_COLUMNS)].nunique()
    constants = tuple(distinct.index[distinct.eq(1)])
    candidates = config.feature_candidates or SENSOR_COLUMNS
    features = tuple(name for name in candidates if name not in constants)
    if not features:
        raise ValueError("Aucune variable candidate ne varie dans les moteurs d'entraînement.")

    columns = list(features)
    scaler = StandardScaler().fit(train[columns])
    train = train.astype(dict.fromkeys(columns, np.float64))
    validation = validation.astype(dict.fromkeys(columns, np.float64))
    train[columns] = scaler.transform(train[columns])
    validation[columns] = scaler.transform(validation[columns])
    scaling_stats = pd.DataFrame(
        {
            "train_mean": train[columns].mean(),
            "train_std": train[columns].std(ddof=0),
            "validation_mean": validation[columns].mean(),
            "validation_std": validation[columns].std(ddof=0),
        }
    )
    np.testing.assert_allclose(scaling_stats["train_mean"], 0, atol=1e-8)
    np.testing.assert_allclose(scaling_stats["train_std"], 1, atol=1e-8)

    return PreparedData(
        train_ids=train_ids,
        validation_ids=validation_ids,
        features=features,
        constants=constants,
        scaler=scaler,
        train=create_windows(train, features, config.window_size, config.stride),
        validation=create_windows(validation, features, config.window_size, config.stride),
        validation_truncated=create_truncated_windows(
            validation, features, config.window_size, config.seed
        ),
        scaling_stats=scaling_stats,
    )


def save_prepared_data(
    data: PreparedData, config: PreprocessingConfig, directory: Path
) -> list[Path]:
    """Enregistre le découpage, le scaler et les trois ensembles NumPy."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    scaler_path = directory / "scaler.joblib"
    paths = [manifest_path, scaler_path]
    manifest = {
        "source": "train_FD001.txt",
        "config": asdict(config),
        "train_engine_ids": data.train_ids,
        "validation_engine_ids": data.validation_ids,
        "features": data.features,
        "constant_measurements": data.constants,
        "excluded_measurements": [
            name for name in MEASUREMENT_COLUMNS if name not in data.features
        ],
        "metadata_columns": METADATA_COLUMNS,
        "datasets": {},
    }
    for name in ("train", "validation", "validation_truncated"):
        sequences = getattr(data, name)
        path = directory / f"{name}.npz"
        metadata = {column: values.to_numpy() for column, values in sequences.metadata.items()}
        np.savez_compressed(path, X=sequences.X, y=sequences.y, **metadata)
        manifest["datasets"][name] = {
            "file": path.name,
            "X_shape": sequences.X.shape,
            "y_shape": sequences.y.shape,
        }
        paths.append(path)
    joblib.dump(data.scaler, scaler_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths


def main():
    """Exécute le pipeline FD001 depuis la ligne de commande."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    config = PreprocessingConfig.from_json(args.config)
    prepared = prepare_data(load_train("FD001"), config)
    paths = save_prepared_data(prepared, config, args.output)
    print(f"Moteurs d’entraînement : {len(prepared.train_ids)}")
    print(f"Moteurs de validation : {len(prepared.validation_ids)}")
    print("Variables conservées :", ", ".join(prepared.features))
    for label, sequences in (
        ("Entraînement", prepared.train),
        ("Validation exhaustive", prepared.validation),
        ("Validation tronquée", prepared.validation_truncated),
    ):
        print(f"{label} : X {sequences.X.shape}, y {sequences.y.shape}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
