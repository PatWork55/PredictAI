"""Représentations tabulaires de fenêtres multicapteurs."""

import numpy as np


def build_features(windows: np.ndarray, representation: str) -> np.ndarray:
    """Retourne la dernière observation ou quatre blocs de statistiques par capteur.

    Les blocs temporels suivent l'ordre dernière valeur, moyenne, écart-type
    de population (ddof=0), puis différence dernière moins première.
    """
    windows = np.asarray(windows)
    if windows.ndim != 3 or not windows.shape[1] or not windows.shape[2]:
        raise ValueError(
            "Format attendu : (fenêtres, cycles, capteurs), avec cycles et capteurs non vides."
        )
    if representation == "last":
        return windows[:, -1, :]
    if representation == "temporal":
        return np.concatenate(
            (
                windows[:, -1, :],
                windows.mean(axis=1),
                windows.std(axis=1, ddof=0),
                windows[:, -1, :] - windows[:, 0, :],
            ),
            axis=1,
        )
    raise ValueError(f"Représentation inconnue : {representation}.")
