"""Entraîne les réseaux LSTM et GRU sur les mêmes données que le MLP FD001."""

import argparse
import json
from pathlib import Path

from scripts.train_baselines import DEFAULT_INPUT, ROOT, load_prepared_datasets
from scripts.train_mlp import DEFAULT_OUTPUT as MLP_OUTPUT
from src.models.gru import RULGRU
from src.models.lstm import RULLSTM
from src.training.experiment import prepared_hashes, train_and_save
from src.training.neural import TrainingConfig, TargetScaling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mlp-config", type=Path, default=MLP_OUTPUT / "config.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    reference = json.loads(args.mlp_config.read_text(encoding="utf-8"))
    hashes = prepared_hashes(args.input)
    if hashes != reference["input_sha256"]:
        raise ValueError("Les fichiers de prétraitement diffèrent de ceux du MLP.")
    scaling = TargetScaling(**reference["target_scaling"])
    config = TrainingConfig()
    manifest, datasets = load_prepared_datasets(args.input)

    for name, factory, parameters in (("lstm", RULLSTM, 20_801), ("gru", RULGRU, 15_617)):
        print(f"Entraînement du {name.upper()} sur CPU…", flush=True)
        architecture = {
            "architecture": name,
            "input_size": 15,
            "hidden_size": 64,
            "num_layers": 1,
            "batch_first": True,
            "bidirectional": False,
            "output_size": 1,
        }
        train_and_save(
            name,
            factory,
            architecture,
            parameters,
            args.output_root / f"fd001_{name}",
            manifest,
            datasets,
            hashes,
            scaling,
            config,
        )


if __name__ == "__main__":
    main()
