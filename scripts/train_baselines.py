"""Entraîne les cinq références FD001 à partir des artefacts de phase 3."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from mlops.tracking import track_training
from src.evaluation.metrics import regression_metrics
from src.models.features import build_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "artifacts" / "fd001_preprocessing"
DEFAULT_OUTPUT = ROOT / "artifacts" / "fd001_baselines"
DATASET_NAMES = ("train", "validation", "validation_truncated")


def load_prepared_datasets(directory: Path):
    """Lit les trois jeux autorisés et contrôle la cohérence avec le manifeste."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    train_ids = set(manifest["train_engine_ids"])
    validation_ids = set(manifest["validation_engine_ids"])
    if manifest["source"] != "train_FD001.txt" or train_ids & validation_ids:
        raise ValueError("Le manifeste doit décrire FD001 avec des moteurs disjoints.")

    datasets = {}
    for name in DATASET_NAMES:
        path = directory / f"{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            X, y = archive["X"], archive["y"]
            metadata = pd.DataFrame(
                {
                    column: archive[column]
                    for column in ("engine_id", "first_cycle", "last_cycle", "rul_raw")
                }
            )
        expected_ids = train_ids if name == "train" else validation_ids
        info = manifest["datasets"][name]
        expected_window = (manifest["config"]["window_size"], len(manifest["features"]))
        if (
            X.shape != tuple(info["X_shape"])
            or y.shape != tuple(info["y_shape"])
            or X.shape[1:] != expected_window
            or len(X) != len(y)
            or len(y) != len(metadata)
            or not np.isfinite(X).all()
            or not np.isfinite(y).all()
            or set(metadata["engine_id"]) != expected_ids
        ):
            raise ValueError(f"Artefact incohérent avec le manifeste : {name}.")
        if name == "validation_truncated" and (
            metadata["engine_id"].duplicated().any() or metadata["rul_raw"].le(0).any()
        ):
            raise ValueError(
                "La validation tronquée doit avoir une fenêtre avant panne par moteur."
            )
        datasets[name] = (X, y, metadata)
    return manifest, datasets


def model_configurations():
    """Déclare les hyperparamètres fixes utilisés pour la comparaison."""
    boosting = {
        "learning_rate": 0.1,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": 42,
    }
    return (
        ("dummy_mean", "last", DummyRegressor(strategy="mean")),
        ("ridge_last", "last", Ridge(alpha=1.0)),
        ("ridge_temporal", "temporal", Ridge(alpha=1.0)),
        ("hgb_last", "last", HistGradientBoostingRegressor(**boosting)),
        ("hgb_temporal", "temporal", HistGradientBoostingRegressor(**boosting)),
    )


def train_baselines(input_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Ajuste les cinq modèles sur train et enregistre leurs résultats en validation."""
    manifest, datasets = load_prepared_datasets(input_dir)
    matrices = {
        name: {kind: build_features(X, kind) for kind in ("last", "temporal")}
        for name, (X, _, _) in datasets.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    records, predictions, configurations = [], [], {}
    feature_names = manifest["features"]
    temporal_names = [
        f"{statistic}__{sensor}"
        for statistic in ("last", "mean", "std", "delta")
        for sensor in feature_names
    ]
    with threadpool_limits(limits=1):
        for name, representation, model in model_configurations():
            training_features = matrices["train"][representation]
            start = perf_counter()
            model.fit(training_features, datasets["train"][1])
            fit_seconds = perf_counter() - start
            model_path = f"{name}.joblib"
            joblib.dump(model, output_dir / model_path)
            configurations[name] = {
                "estimator": type(model).__name__,
                "file": model_path,
                "representation": representation,
                "feature_names": feature_names if representation == "last" else temporal_names,
                "parameters": model.get_params(),
                "fit_seconds": fit_seconds,
            }
            for split in DATASET_NAMES[1:]:
                _, actual, metadata = datasets[split]
                raw_prediction = model.predict(matrices[split][representation])
                prediction = np.maximum(raw_prediction, 0)
                records.append(
                    {
                        "model": name,
                        "split": split,
                        "observations": len(actual),
                        "fit_seconds": fit_seconds,
                        **regression_metrics(actual, prediction),
                    }
                )
                predictions.append(
                    metadata.assign(
                        model=name,
                        split=split,
                        rul_true=actual,
                        prediction_raw=raw_prediction,
                        prediction=prediction,
                        error=prediction - actual,
                    )
                )

    results = pd.DataFrame(records)
    results.to_csv(output_dir / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output_dir / "predictions.csv", index=False)
    archive_names = ["manifest.json", *(f"{name}.npz" for name in DATASET_NAMES)]
    config = {
        "input_sha256": {
            name: sha256((input_dir / name).read_bytes()).hexdigest() for name in archive_names
        },
        "preprocessing": manifest,
        "prediction_floor": 0,
        "temporal_std_ddof": 0,
        "training_threads": 1,
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "models": configurations,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name, parameters in configurations.items():
        track_training(
            name,
            {"model": name, "preprocessing": manifest["config"], **parameters},
            [row for row in records if row["model"] == name],
            [
                output_dir / file
                for file in (parameters["file"], "config.json", "metrics.csv", "predictions.csv")
            ],
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    results = train_baselines(args.input, args.output)
    print(results.round(4).to_string(index=False))
    print(f"Résultats et modèles enregistrés dans {args.output}")


if __name__ == "__main__":
    main()
