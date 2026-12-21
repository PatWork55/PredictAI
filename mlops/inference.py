"""Contrat tabulaire du modèle PredictAI empaqueté dans le registre."""

import numpy as np
import pandas as pd


def predict_windows(predictor, data: pd.DataFrame) -> pd.DataFrame:
    """Prédit une RUL par fenêtre brute de 30 cycles, dans l’ordre des identifiants reçus."""
    expected = {"window_id", "cycle", *predictor.sensors}
    if set(data.columns) != expected or not data.columns.is_unique or data.empty:
        raise ValueError("Colonnes attendues : window_id, cycle et les 15 capteurs du manifeste.")
    if data["window_id"].isna().any():
        raise ValueError("Chaque ligne doit avoir un identifiant de fenêtre.")
    rows = []
    for window_id, window in data.groupby("window_id", sort=False):
        cycles = window["cycle"].to_numpy()
        if (
            len(window) != 30
            or not np.isfinite(cycles).all()
            or cycles[0] < 1
            or not np.equal(cycles, np.floor(cycles)).all()
            or not np.all(np.diff(cycles) == 1)
        ):
            raise ValueError(
                f"{window_id} : 30 cycles entiers consécutifs et croissants sont requis."
            )
        measures = window[list(predictor.sensors)]
        if not np.isfinite(measures.to_numpy(dtype=float)).all():
            raise ValueError(f"{window_id} : les mesures doivent être finies.")
        rows.append(
            {
                "window_id": str(window_id),
                "rul_cycles": predictor.predict(measures.to_dict("records")),
            }
        )
    return pd.DataFrame(rows)
