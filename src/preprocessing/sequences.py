"""Construit des fenêtres temporelles à partir de trajectoires préparées."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


METADATA_COLUMNS = ["engine_id", "first_cycle", "last_cycle", "rul_target", "rul_raw"]


@dataclass
class Sequences:
    """Regroupe les entrées, les cibles et les métadonnées dans le même ordre."""

    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


def create_windows(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    window_size: int = 30,
    stride: int = 1,
) -> Sequences:
    """Prend la cible au dernier cycle de chaque fenêtre d'un même moteur."""
    if window_size < 1 or stride < 1:
        raise ValueError("La taille de fenêtre et le pas doivent être positifs.")
    if not features:
        raise ValueError("Il faut au moins une variable explicative.")

    windows, records = [], []
    ordered = frame.sort_values(["engine_id", "cycle"])
    for engine_id, trajectory in ordered.groupby("engine_id", sort=False):
        cycles = trajectory["cycle"].to_numpy()
        if not np.all(np.diff(cycles) == 1):
            raise ValueError(f"Les cycles du moteur {engine_id} doivent être consécutifs.")

        values = trajectory[list(features)].to_numpy(dtype=np.float32)
        targets = trajectory["rul_target"].to_numpy(dtype=np.int64)
        raw_targets = trajectory["rul_raw"].to_numpy(dtype=np.int64)
        for start in range(0, len(cycles) - window_size + 1, stride):
            end = start + window_size - 1
            windows.append(values[start : end + 1])
            records.append((engine_id, cycles[start], cycles[end], targets[end], raw_targets[end]))

    metadata = pd.DataFrame(records, columns=METADATA_COLUMNS, dtype=np.int64)
    X = np.asarray(windows, dtype=np.float32).reshape(-1, window_size, len(features))
    y = metadata["rul_target"].to_numpy(copy=True)
    return Sequences(X, y, metadata)


def create_truncated_windows(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    window_size: int,
    seed: int,
) -> Sequences:
    """Tire un cycle avant panne puis utilise uniquement la fin du préfixe observé."""
    rng = np.random.default_rng(seed)
    prefixes = []
    for engine_id, trajectory in frame.sort_values("cycle").groupby("engine_id", sort=True):
        if len(trajectory) <= window_size:
            raise ValueError(f"Le moteur {engine_id} est trop court pour une fenêtre avant panne.")
        # L'indice de fin est inclusif et le dernier cycle (panne) est exclu du tirage.
        end = rng.integers(window_size - 1, len(trajectory) - 1)
        prefix = trajectory.iloc[: end + 1]
        prefixes.append(prefix.tail(window_size))
    if not prefixes:
        raise ValueError("Il faut au moins un moteur pour simuler une troncature.")
    return create_windows(pd.concat(prefixes), features, window_size)
