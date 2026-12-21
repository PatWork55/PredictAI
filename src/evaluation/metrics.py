"""Métriques communes pour l'évaluation de la RUL."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def _aligned_vectors(y_true, y_pred):
    actual = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError(
            "Les cibles et prédictions doivent être des vecteurs non vides de même forme."
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Les cibles et prédictions doivent être finies.")
    return actual, predicted


def nasa_score(y_true, y_pred) -> float:
    """Additionne les pénalités asymétriques, avec d = prédiction − valeur réelle."""
    actual, predicted = _aligned_vectors(y_true, y_pred)
    error = predicted - actual
    exponent = np.where(error < 0, -error / 13, error / 10)
    return float(np.expm1(exponent).sum())


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calcule les métriques sur les prédictions déjà post-traitées."""
    actual, predicted = _aligned_vectors(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "nasa_score": nasa_score(actual, predicted),
    }
