"""Journalisation facultative d'expériences à partir de résultats PredictAI."""

import json
import os


METRICS = ("mae", "rmse", "r2", "nasa_score", "observations", "engines", "batch_inference_ms")


def flatten_parameters(values, prefix=""):
    """Traduit les configurations imbriquées en paramètres MLflow."""
    params = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            params.update(flatten_parameters(value, f"{name}."))
        elif isinstance(value, (list, tuple)) or value is None:
            params[name] = json.dumps(value, ensure_ascii=False)
        else:
            params[name] = value
    return params


def split_metrics(rows):
    """Sépare les métriques par partition sans renommer leurs valeurs."""
    return {
        f"{row['split']}/{key}": float(row[key])
        for row in rows
        for key in METRICS
        if key in row and row[key] is not None
    }


def log_results(mlflow, parameters, rows, history=()):
    mlflow.log_params(flatten_parameters(parameters))
    mlflow.log_metrics(split_metrics(rows))
    for row in history:
        mlflow.log_metrics(
            {f"epoch/{key}": float(value) for key, value in row.items() if key != "epoch"},
            step=int(row["epoch"]),
        )


def track_training(name, parameters, rows, files, history=()):
    """Envoie les résultats d'un futur entraînement après leur sauvegarde locale."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(os.environ.get("PREDICTAI_MLFLOW_EXPERIMENT", "PredictAI-FD001-Training"))
    with mlflow.start_run(run_name=name, tags={"predictai.origin": "training"}):
        log_results(mlflow, parameters, rows, history)
        for file in files:
            mlflow.log_artifact(str(file), artifact_path="outputs")
