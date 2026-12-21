"""Entraînement, évaluation et export communs aux réseaux FD001."""

from dataclasses import asdict
from hashlib import sha256
import json
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from mlops.tracking import track_training
from src.evaluation.metrics import regression_metrics
from src.training.neural import TrainingConfig, TargetScaling, evaluate, fit_network, make_loader


def prepared_hashes(directory):
    """Identifie précisément les trois jeux et leur manifeste."""
    names = ("manifest.json", "train.npz", "validation.npz", "validation_truncated.npz")
    return {name: sha256((directory / name).read_bytes()).hexdigest() for name in names}


def train_and_save(
    name,
    model_factory,
    architecture,
    expected_parameters,
    output,
    manifest,
    datasets,
    input_sha256,
    scaling: TargetScaling,
    config: TrainingConfig,
):
    """Entraîne un réseau et exporte ses résultats dans le format commun FD001."""
    loaders = {
        name: make_loader(X, y, scaling, config, shuffle=name == "train")
        for name, (X, y, _) in datasets.items()
    }

    start = perf_counter()
    model, history, best_epoch = fit_network(
        model_factory,
        loaders["train"],
        loaders["validation"],
        datasets["validation"][1],
        scaling,
        config,
    )
    fit_seconds = perf_counter() - start
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert parameters == expected_parameters

    records, predictions = [], []
    for split in ("validation", "validation_truncated"):
        _, y, metadata = datasets[split]
        _, predicted = evaluate(model, loaders[split], nn.MSELoss(), scaling)
        records.append(
            {
                "model": name,
                "split": split,
                "observations": len(y),
                "fit_seconds": fit_seconds,
                **regression_metrics(y, predicted),
            }
        )
        predictions.append(
            metadata.assign(
                model=name,
                split=split,
                rul_true=y,
                prediction=predicted,
                error=predicted - y,
            )
        )

    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "model_state.pt")
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    metrics = pd.DataFrame(records)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    run = {
        "training": asdict(config),
        "target_scaling": asdict(scaling),
        "device": "cpu",
        "torch_version": torch.__version__,
        "input_shape": [30, 15],
        **architecture,
        "parameters": parameters,
        "features": manifest["features"],
        "best_epoch": best_epoch,
        "epochs": len(history),
        "fit_seconds": fit_seconds,
        "prediction_floor": 0,
        "input_sha256": input_sha256,
    }
    (output / "config.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    track_training(
        name,
        {"model": name, "preprocessing": manifest["config"], **run},
        records,
        [
            output / file
            for file in (
                "model_state.pt",
                "config.json",
                "history.csv",
                "metrics.csv",
                "predictions.csv",
            )
        ],
        history,
    )
    print(
        f"{parameters} paramètres, {len(history)} époques, meilleure époque {best_epoch}, {fit_seconds:.2f} s"
    )
    print(metrics.round(4).to_string(index=False))
