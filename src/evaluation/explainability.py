"""Calcule les importances et attributions locales du MLP FD001."""

import numpy as np
import torch


def permutation_importance(windows, actual, predict, repeats=100, seed=42):
    """Permute un capteur entier entre fenêtres et mesure la hausse de RMSE."""
    rng = np.random.default_rng(seed)
    baseline = np.sqrt(np.mean((predict(windows) - actual) ** 2))
    changes = np.empty((repeats, windows.shape[2]))
    shuffled = windows.copy()
    for repeat in range(repeats):
        order = rng.permutation(len(windows))
        for sensor in range(windows.shape[2]):
            shuffled[:, :, sensor] = windows[order, :, sensor]
            rmse = np.sqrt(np.mean((predict(shuffled) - actual) ** 2))
            changes[repeat, sensor] = rmse - baseline
            shuffled[:, :, sensor] = windows[:, :, sensor]
    return baseline, changes


def integrated_gradients(predict_cycles, windows, steps=128):
    """Intègre les gradients le long du segment entre zéro et chaque fenêtre."""
    if steps < 1:
        raise ValueError("Il faut au moins un intervalle d’intégration.")
    weights = torch.linspace(0, 1, steps + 1, dtype=windows.dtype, device=windows.device)
    path = (weights[:, None, None, None] * windows.detach()[None]).requires_grad_()
    predictions = predict_cycles(path.flatten(0, 1))
    (gradients,) = torch.autograd.grad(predictions.sum(), path)
    integral = ((gradients[:-1] + gradients[1:]) / 2).mean(dim=0)
    return windows.detach() * integral
