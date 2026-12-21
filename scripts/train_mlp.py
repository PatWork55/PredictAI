"""Entraîne le MLP FD001 à partir des mêmes fenêtres que les références classiques."""

import argparse
from pathlib import Path

from scripts.train_baselines import DEFAULT_INPUT, ROOT, load_prepared_datasets
from src.models.mlp import RULMLP
from src.training.experiment import prepared_hashes, train_and_save
from src.training.neural import TrainingConfig, TargetScaling


DEFAULT_OUTPUT = ROOT / "artifacts" / "fd001_mlp"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest, datasets = load_prepared_datasets(args.input)
    train_and_save(
        "mlp",
        RULMLP,
        {"layers": [450, 128, 64, 1]},
        66_049,
        args.output,
        manifest,
        datasets,
        prepared_hashes(args.input),
        TargetScaling.fit(datasets["train"][1]),
        TrainingConfig(),
    )


if __name__ == "__main__":
    main()
