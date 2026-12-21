"""Prépare le test FD001 et quantifie l'incertitude par rééchantillonnage des moteurs."""

import numpy as np


def prepare_test_windows(frame, rul, scaler, features, window_size):
    """Sélectionne les derniers cycles observés et aligne les cibles par moteur."""
    ordered = frame.sort_values(["engine_id", "cycle"])
    counts = ordered.groupby("engine_id", sort=True).size()
    if counts.empty or not rul.index.is_unique or set(counts.index) != set(rul.index):
        raise ValueError("Les identifiants des trajectoires et des RUL officielles diffèrent.")
    short = counts[counts.lt(window_size)]
    if not short.empty:
        raise ValueError(f"Moteurs avec moins de {window_size} cycles : {short.to_dict()}.")
    if not ordered["cycle"].eq(ordered.groupby("engine_id").cumcount() + 1).all():
        raise ValueError(
            "Les cycles de test doivent débuter à 1 et être consécutifs pour chaque moteur."
        )
    if list(scaler.feature_names_in_) != list(features):
        raise ValueError("L'ordre des capteurs diffère de celui enregistré par le scaler.")

    tail = ordered.groupby("engine_id", sort=True).tail(window_size)
    values = scaler.transform(tail[list(features)]).astype(np.float32)
    y = rul.reindex(counts.index).to_numpy()
    if not np.isfinite(values).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Le test contient des entrées ou cibles invalides.")
    metadata = (
        tail.groupby("engine_id")["cycle"].agg(first_cycle="min", last_cycle="max").reset_index()
    )
    return values.reshape(len(counts), window_size, len(features)), y, metadata


def bootstrap_intervals(errors, draws):
    """Calcule les intervalles percentiles à 95 % avec des indices communs aux modèles."""
    sample = np.asarray(errors, dtype=np.float64)[draws]
    mae = np.abs(sample).mean(axis=1)
    rmse = np.sqrt(np.square(sample).mean(axis=1))
    mae_low, mae_high = np.quantile(mae, [0.025, 0.975])
    rmse_low, rmse_high = np.quantile(rmse, [0.025, 0.975])
    return {
        "mae_ci_low": mae_low,
        "mae_ci_high": mae_high,
        "rmse_ci_low": rmse_low,
        "rmse_ci_high": rmse_high,
    }
