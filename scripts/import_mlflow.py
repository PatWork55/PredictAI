"""Importe les neuf expériences historiques FD001 puis enregistre le MLP vérifié."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

from mlops.tracking import log_results
from scripts.verify_science import main as verify_science


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FINAL = ARTIFACTS / "fd001_final_evaluation"
PREP = ARTIFACTS / "fd001_preprocessing"
REFERENCE = ROOT / "configs" / "cmapss_reference.json"
EXPERIMENT = "PredictAI-FD001-Retrospective"
REGISTRY_NAME = "PredictAI-RUL-MLP"
ALIAS = "deployment-candidate"
ORIGIN = "retrospective"
SPLIT_NAMES = {
    "validation": "validation_exhaustive",
    "validation_truncated": "validation_truncated",
}
NETWORKS = ("mlp", "lstm", "gru", "transformer")
LIMITS = (
    "Démonstrateur académique FD001. Fenêtres brutes de 30 cycles observés. "
    "Sortie en cycles simulés. Le modèle ne constitue pas un système certifié "
    "pour la maintenance aéronautique réelle."
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory():
    """Lit exclusivement les résultats FD001 figés et construit les neuf charges."""
    baseline = ARTIFACTS / "fd001_baselines"
    config = read_json(baseline / "config.json")
    official = read_rows(FINAL / "metrics.csv")
    preprocessing = read_json(PREP / "manifest.json")["config"]
    inventory = {}
    for name in (*config["models"], *NETWORKS):
        classical = name in config["models"]
        directory = baseline if classical else ARTIFACTS / f"fd001_{name}"
        info = config["models"][name] if classical else read_json(directory / "config.json")
        validation = [
            dict(row, split=SPLIT_NAMES[row["split"]])
            for row in read_rows(directory / "metrics.csv")
            if row["model"] == name
        ]
        test = [dict(row, split="test_fd001_official") for row in official if row["model"] == name]
        if (
            len(validation) != 2
            or {row["split"] for row in validation} != set(SPLIT_NAMES.values())
            or len(test) != 1
        ):
            raise ValueError(f"Partitions incohérentes pour {name}.")
        fields = (
            "estimator",
            "architecture",
            "representation",
            "parameters",
            "fit_seconds",
            "epochs",
            "best_epoch",
            "device",
            "torch_version",
            "training",
            "input_size",
            "hidden_size",
            "num_layers",
            "batch_first",
            "bidirectional",
            "d_model",
            "nhead",
            "dim_feedforward",
            "dropout",
            "layers",
            "projection",
            "position_encoding",
            "output_size",
            "causal",
            "target_scaling",
        )
        params = {
            "model": name,
            "preprocessing": preprocessing,
            **{field: info[field] for field in fields if field in info},
        }
        weights = directory / info.get("file", "model_state.pt")
        files = [
            weights,
            directory / "config.json",
            PREP / "manifest.json",
            REFERENCE,
            FINAL / "frozen_models.json",
            FINAL / "protocol.md",
            *sorted(directory.glob("*.png")),
        ]
        history = directory / "history.csv"
        if history.is_file():
            files.append(history)
        if name in ("lstm", "gru"):
            files.append(ROOT / "notebooks" / "05_lstm_gru.ipynb")
        if name == "mlp":
            files.extend([PREP / "scaler.joblib", FINAL / "evaluation.json"])
        hashes = {str(path.relative_to(ROOT)): digest(path) for path in files}
        rows = validation + test
        key = sha256(json.dumps([params, rows, hashes], sort_keys=True).encode()).hexdigest()
        inventory[name] = {
            "params": params,
            "metrics": rows,
            "files": files,
            "hashes": hashes,
            "history": read_rows(history) if history.is_file() else [],
            "key": key,
        }
    if len(inventory) != 9:
        raise ValueError("Neuf configurations FD001 attendues.")
    return inventory


def import_runs(mlflow, client, entries):
    """Réutilise les runs déjà terminés pour le même instantané."""
    experiment = mlflow.set_experiment(EXPERIMENT)
    run_ids = {}
    for name, entry in entries.items():
        key = entry["key"]
        matches = client.search_runs(
            [experiment.experiment_id], filter_string=(f"tags.`predictai.snapshot` = '{key}'")
        )
        finished = next(
            (run for run in matches if run.data.tags.get("predictai.import_complete") == "true"),
            None,
        )
        if finished:
            run_ids[name] = finished.info.run_id
            print(f"{name} : run réutilisé {finished.info.run_id}")
            continue
        options = {"run_id": matches[0].info.run_id} if matches else {"run_name": name}
        with mlflow.start_run(experiment_id=experiment.experiment_id, **options) as run:
            mlflow.set_tags(
                {
                    "predictai.origin": ORIGIN,
                    "predictai.snapshot": key,
                    "predictai.dataset": "FD001",
                    "mlflow.note.content": "Import rétrospectif des résultats enregistrés. Entraînement initial hors MLflow.",
                }
            )
            log_results(mlflow, entry["params"], entry["metrics"], entry["history"])
            mlflow.log_dict(entry["hashes"], "provenance/sha256.json")
            mlflow.log_dict(entry["metrics"], "evaluation/metrics.json")
            for path in entry["files"]:
                mlflow.log_artifact(str(path), artifact_path=str(path.relative_to(ROOT).parent))
            mlflow.set_tag("predictai.import_complete", "true")
            run_ids[name] = run.info.run_id
        print(f"{name} : run importé {run_ids[name]}")
    return run_ids


PACKAGE_CODE = (
    "mlops/pyfunc_model.py",
    "api/inference.py",
    "api/monitoring.py",
    "src/models/mlp.py",
    "mlops/inference.py",
)


def package_fingerprint(snapshot_key):
    """Sépare l’identité du paquet exécutable de celle du run historique."""
    sources = {relative: digest(ROOT / relative) for relative in PACKAGE_CODE}
    sources["builder"] = digest(Path(__file__))
    return sha256(json.dumps([snapshot_key, sources], sort_keys=True).encode()).hexdigest()


def registry_input_example(sensors):
    """Crée une fenêtre illustrative à partir des moyennes apprises du scaler."""
    import joblib
    import pandas as pd

    scaler = joblib.load(PREP / "scaler.joblib")
    columns = {sensor: float(mean) for sensor, mean in zip(sensors, scaler.mean_, strict=True)}
    return pd.DataFrame(
        [{"window_id": "exemple", "cycle": cycle, **columns} for cycle in range(1, 31)]
    )


def save_registry_model(mlflow, client, run_id, entry, package_path, package_key):
    """Construit un modèle PyFunc autonome à partir des fichiers du MLP figé."""
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    sensors = read_json(PREP / "manifest.json")["features"]
    signature = ModelSignature(
        inputs=Schema(
            [
                ColSpec("string", "window_id"),
                ColSpec("long", "cycle"),
                *(ColSpec("double", sensor) for sensor in sensors),
            ]
        ),
        outputs=Schema([ColSpec("string", "window_id"), ColSpec("double", "rul_cycles")]),
    )
    with tempfile.TemporaryDirectory(prefix="predictai-model-") as directory:
        temp = Path(directory)
        snapshot = temp / "snapshot"
        for relative in (
            "fd001_mlp/model_state.pt",
            "fd001_mlp/config.json",
            "fd001_preprocessing/scaler.joblib",
            "fd001_preprocessing/manifest.json",
            "fd001_final_evaluation/metrics.csv",
        ):
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ARTIFACTS / relative, target)
        for relative in PACKAGE_CODE[1:]:
            target = temp / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        output = temp / "model"
        mlflow.pyfunc.save_model(
            path=str(output),
            python_model=str(ROOT / "mlops" / "pyfunc_model.py"),
            artifacts={"snapshot": str(snapshot)},
            code_paths=[str(temp / "source" / name) for name in ("api", "src", "mlops")],
            signature=signature,
            input_example=registry_input_example(sensors),
            metadata={
                "dataset": "NASA C-MAPSS FD001",
                "limits": LIMITS,
                "snapshot_sha256": entry["key"],
                "package_sha256": package_key,
                "origin": ORIGIN,
                "reference_metrics": entry["metrics"],
            },
            pip_requirements=[
                "--extra-index-url https://download.pytorch.org/whl/cpu",
                "torch==2.6.0+cpu",
                "numpy==2.5.4",
                "pandas==3.0.5",
                "scikit-learn==1.9.1",
                "joblib==1.6.0",
                "mlflow==3.18.2",
                "prometheus-client==0.27.0",
            ],
        )
        client.log_artifacts(run_id, str(output), artifact_path=package_path)
        client.log_dict(run_id, {"sha256": package_key}, f"{package_path}/upload_complete.json")


def verify_predictions(model):
    """Compare les 100 fenêtres brutes aux sorties officielles conservées."""
    import numpy as np
    import pandas as pd
    from src.data.loader import load_test

    sensors = read_json(PREP / "manifest.json")["features"]
    reference = (
        pd.read_csv(FINAL / "predictions.csv").query("model == 'mlp'").sort_values("engine_id")
    )
    raw = load_test("FD001").sort_values(["engine_id", "cycle"])
    windows = raw.groupby("engine_id", sort=True).tail(30).copy()
    windows["window_id"] = windows["engine_id"].astype(str)
    prediction = model.predict(
        windows[["window_id", "cycle", *sensors]].astype(
            {"cycle": "int64", **dict.fromkeys(sensors, "float64")}
        )
    )
    if len(reference) != 100:
        raise ValueError("Cent prédictions officielles MLP sont requises.")
    np.testing.assert_array_equal(prediction.window_id, reference.engine_id.astype(str).to_numpy())
    np.testing.assert_allclose(prediction.rul_cycles, reference.prediction, rtol=0, atol=1e-4)
    print("MLP rechargé : 100 prédictions FD001 concordantes à 0,0001 cycle près.")


def register_mlp(mlflow, client, run_id, entry):
    package_key = package_fingerprint(entry["key"])
    package_path = f"model_packages/{package_key}"
    source = f"runs:/{run_id}/{package_path}"
    versions = client.search_model_versions(f"name = '{REGISTRY_NAME}'")
    version = next(
        (row for row in versions if row.tags.get("predictai.package") == package_key), None
    )
    if version is None:
        files = {item.path for item in client.list_artifacts(run_id, package_path)}
        if not {f"{package_path}/MLmodel", f"{package_path}/upload_complete.json"} <= files:
            save_registry_model(mlflow, client, run_id, entry, package_path, package_key)
        verify_predictions(mlflow.pyfunc.load_model(source))
        version = mlflow.register_model(
            source,
            REGISTRY_NAME,
            tags={
                "predictai.snapshot": entry["key"],
                "predictai.package": package_key,
                "predictai.origin": ORIGIN,
            },
        )
        client.update_model_version(REGISTRY_NAME, version.version, description=LIMITS)
    verify_predictions(mlflow.pyfunc.load_model(f"models:/{REGISTRY_NAME}/{version.version}"))
    aliases = client.get_registered_model(REGISTRY_NAME).aliases or {}
    if ALIAS in aliases and str(aliases[ALIAS]) != str(version.version):
        raise ValueError(f"L’alias {ALIAS} pointe déjà vers une autre version ; il est conservé.")
    if ALIAS not in aliases:
        client.set_registered_model_alias(REGISTRY_NAME, ALIAS, version.version)
    print(f"{REGISTRY_NAME} v{version.version} → {ALIAS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Vérifie les données d’import sans MLflow."
    )
    mode.add_argument(
        "--import-only", action="store_true", help="Importe les runs sans ouvrir le test brut."
    )
    args = parser.parse_args()
    verify_science()
    entries = inventory()
    if args.dry_run:
        for name, entry in entries.items():
            print(
                f"{name} : 3 partitions, {len(entry['history'])} époques, "
                f"{len(entry['files'])} fichiers ; SHA-256 {entry['key']}"
            )
        return
    import mlflow

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_registry_uri(args.tracking_uri)
    client = mlflow.tracking.MlflowClient()
    runs = import_runs(mlflow, client, entries)
    if not args.import_only:
        register_mlp(mlflow, client, runs["mlp"], entries["mlp"])


if __name__ == "__main__":
    main()
