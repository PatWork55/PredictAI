"""Entraîne le Transformer Encoder sur les mêmes données que le MLP FD001."""

import argparse
import json
from pathlib import Path

from scripts.train_baselines import DEFAULT_INPUT, ROOT, load_prepared_datasets
from scripts.train_mlp import DEFAULT_OUTPUT as MLP_OUTPUT
from src.models.transformer import RULTransformer
from src.training.experiment import prepared_hashes, train_and_save
from src.training.neural import TrainingConfig, TargetScaling


DEFAULT_OUTPUT = ROOT / "artifacts" / "fd001_transformer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mlp-config", type=Path, default=MLP_OUTPUT / "config.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    reference = json.loads(args.mlp_config.read_text(encoding="utf-8"))
    hashes = prepared_hashes(args.input)
    if hashes != reference["input_sha256"]:
        raise ValueError("Les fichiers de prétraitement diffèrent de ceux du MLP.")
    scaling = TargetScaling(**reference["target_scaling"])
    config = TrainingConfig(**reference["training"])
    manifest, datasets = load_prepared_datasets(args.input)
    architecture = {
        "architecture": "transformer_encoder",
        "projection": [15, 32],
        "position_encoding": "sinusoidal",
        "d_model": 32,
        "nhead": 4,
        "dim_feedforward": 64,
        "dropout": 0.1,
        "num_layers": 2,
        "batch_first": True,
        "causal": False,
        "output_size": 1,
    }
    print("Entraînement du Transformer Encoder sur CPU…", flush=True)
    train_and_save(
        "transformer",
        RULTransformer,
        architecture,
        17_633,
        args.output,
        manifest,
        datasets,
        hashes,
        scaling,
        config,
    )


if __name__ == "__main__":
    main()
