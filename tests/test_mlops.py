"""Contrôle les données d'import historiques et le contrat d'inférence du registre."""

import builtins

import pandas as pd
import pytest

from api.inference import Predictor
from mlops.inference import predict_windows
from mlops.tracking import flatten_parameters, split_metrics, track_training
from scripts.import_mlflow import (
    ALIAS,
    ARTIFACTS,
    EXPERIMENT,
    FINAL,
    REGISTRY_NAME,
    import_runs,
    inventory,
    register_mlp,
    verify_predictions,
)


def test_inventory_uses_frozen_values_and_checkpoints():
    entries = inventory()
    official = pd.read_csv(FINAL / "metrics.csv").set_index("model")
    assert set(entries) == set(official.index)
    assert len({entry["key"] for entry in entries.values()}) == 9
    for name, entry in entries.items():
        metrics = split_metrics(entry["metrics"])
        for metric in ("mae", "rmse", "r2", "nasa_score"):
            assert metrics[f"test_fd001_official/{metric}"] == pytest.approx(
                official.loc[name, metric]
            )
        assert all(
            f"{split}/rmse" in metrics
            for split in ("validation_exhaustive", "validation_truncated")
        )
        assert flatten_parameters(entry["params"])["preprocessing.seed"] == 42
        assert any(path.suffix in (".pt", ".joblib") for path in entry["files"])
        assert len(entry["files"]) == len(entry["hashes"])
    assert len(entries["mlp"]["history"]) == entries["mlp"]["params"]["epochs"]


def test_training_without_uri_does_not_import_mlflow(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "mlflow"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    track_training("mlp", {}, [], [])


def test_registry_adapter_reproduces_official_predictions():
    import torch

    torch.set_num_threads(1)
    predictor = Predictor.load(ARTIFACTS)

    class Adapter:
        def predict(self, frame):
            return predict_windows(predictor, frame)

    verify_predictions(Adapter())
    with pytest.raises(ValueError, match="30 cycles"):
        predict_windows(
            predictor,
            pd.DataFrame(
                [
                    {
                        "window_id": "incomplète",
                        "cycle": 1,
                        **dict.fromkeys(predictor.sensors, 0.0),
                    }
                ]
            ),
        )


def test_predictor_load_accepts_str_and_path():
    by_path = Predictor.load(ARTIFACTS)
    by_string = Predictor.load(str(ARTIFACTS))
    assert by_path.info == by_string.info
    sample = [
        {
            name: float(mean)
            for name, mean in zip(by_path.sensors, by_path.scaler.mean_, strict=True)
        }
    ] * 30
    assert by_path.predict(sample) == by_string.predict(sample)


def test_real_mlflow_import_registry_and_idempotency(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'tracking.db'}")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", f"sqlite:///{tmp_path / 'tracking.db'}")
    client = mlflow.tracking.MlflowClient()
    client.create_experiment(EXPERIMENT, artifact_location=(tmp_path / "store").as_uri())
    entries = inventory()
    first = import_runs(mlflow, client, entries)
    assert import_runs(mlflow, client, entries) == first
    experiment = client.get_experiment_by_name(EXPERIMENT)
    assert len(client.search_runs([experiment.experiment_id])) == 9
    mlp_run = client.get_run(first["mlp"])
    assert mlp_run.data.metrics["test_fd001_official/rmse"] == pytest.approx(21.5016, abs=1e-4)
    assert client.list_artifacts(first["mlp"], "artifacts/fd001_mlp")
    client.log_text(first["mlp"], "ancien paquet volontairement invalide", "model/MLmodel")
    register_mlp(mlflow, client, first["mlp"], entries["mlp"])
    register_mlp(mlflow, client, first["mlp"], entries["mlp"])
    assert len(client.search_model_versions(f"name = '{REGISTRY_NAME}'")) == 1
    assert str(client.get_model_version_by_alias(REGISTRY_NAME, ALIAS).version) == "1"
    assert import_runs(mlflow, client, entries) == first
    assert len(client.search_runs([experiment.experiment_id])) == 9
    assert any(
        item.path == "model/MLmodel" for item in client.list_artifacts(first["mlp"], "model")
    )

    # Recharge l’alias dans un interpréteur isolé, sans le dépôt dans sys.path.
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": ""}
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import mlflow
import sys
import pandas as pd

uri, database = sys.argv[1:]
mlflow.set_tracking_uri(database)
mlflow.set_registry_uri(database)
local = mlflow.artifacts.download_artifacts(artifact_uri=uri)
model = mlflow.pyfunc.load_model(local)
example = model.metadata.load_input_example(local)
assert isinstance(example, pd.DataFrame)
assert model.predict(example).window_id.tolist() == ['exemple']
""",
            f"models:/{REGISTRY_NAME}@{ALIAS}",
            f"sqlite:///{tmp_path / 'tracking.db'}",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr


def test_completed_runs_are_reused_without_relogging(capsys):
    from contextlib import contextmanager
    from types import SimpleNamespace

    class Tracker:
        def __init__(self):
            self.runs = []
            self.artifacts = []

        def set_experiment(self, _name):
            return SimpleNamespace(experiment_id="1")

        def search_runs(self, _experiments, filter_string):
            _, key, _ = filter_string.split("'")
            return [run for run in self.runs if run.data.tags["predictai.snapshot"] == key]

        @contextmanager
        def start_run(self, **_kwargs):
            self.active = SimpleNamespace(
                info=SimpleNamespace(run_id=str(len(self.runs))),
                data=SimpleNamespace(tags={}),
            )
            yield self.active
            self.runs.append(self.active)

        def set_tags(self, tags):
            self.active.data.tags.update(tags)

        def set_tag(self, key, value):
            self.set_tags({key: value})

        def log_artifact(self, path, artifact_path):
            self.artifacts.append((path, artifact_path))

        def log_params(self, _value):
            pass

        def log_metrics(self, _value, **_kwargs):
            pass

        def log_dict(self, _value, _path):
            pass

    tracker = Tracker()
    entries = inventory()
    first = import_runs(tracker, tracker, entries)
    count = len(tracker.artifacts)
    assert len(first) == 9
    assert count == sum(len(entry["files"]) for entry in entries.values())
    assert import_runs(tracker, tracker, entries) == first
    assert len(tracker.runs) == 9 and len(tracker.artifacts) == count
    assert capsys.readouterr().out.count("run réutilisé") == 9
