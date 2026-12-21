"""Prépare des fenêtres d'inférence sans données futures ni étiquette de RUL."""

from datetime import datetime

import numpy as np
import pandas as pd


def observed_prefix(trajectory: pd.DataFrame, observed_cycle: int) -> pd.DataFrame:
    """Retourne les observations disponibles à la date simulée."""
    return trajectory.loc[trajectory["cycle"].le(observed_cycle)].sort_values("cycle")


def build_payload(trajectory: pd.DataFrame, observed_cycle: int, sensors: list[str]) -> dict:
    """N'inclut que les cycles autorisés et les mesures brutes des capteurs demandés."""
    window = observed_prefix(trajectory, observed_cycle).tail(30)
    expected = np.arange(observed_cycle - 29, observed_cycle + 1)
    if not np.array_equal(window["cycle"].to_numpy(), expected) or observed_cycle < 30:
        raise ValueError("Trente cycles consécutifs sont requis au cycle sélectionné.")
    return {
        "cycles": [
            {"cycle": int(cycle), "sensors": dict(zip(sensors, map(float, values)))}
            for cycle, *values in window[["cycle", *sensors]].itertuples(index=False, name=None)
        ]
    }


def prediction_record(engine: int, cycle: int, response: dict) -> dict:
    """Conserve une prédiction en session, sans étiquette rétrospective."""
    if response["last_cycle"] != cycle:
        raise ValueError("La réponse de l’API correspond à un autre cycle.")
    return {
        "moteur": engine,
        "cycle": cycle,
        "rul_cycles": float(response["rul_cycles"]),
        "version": response["model_version"],
        "heure": datetime.now().strftime("%H:%M:%S"),
    }


def state_for_rul(rul: float, normal: int, monitoring: int, attention: int) -> str:
    """Classe une estimation selon les seuils illustratifs de la session."""
    if not 0 <= attention < monitoring < normal:
        raise ValueError("Les seuils doivent être positifs et strictement croissants.")
    if rul > normal:
        return "Normal"
    if rul >= monitoring:
        return "Surveillance"
    if rul >= attention:
        return "Attention"
    return "Critique"


def scheduled_cycle(cycle: int, last_cycle: int, now: float, due: float) -> int | None:
    """Avance d’un seul cycle à l’échéance sans dépasser les observations."""
    return cycle + 1 if now >= due and cycle < last_cycle else None


def api_availability(get, base_url: str) -> bool:
    """Interroge la disponibilité réelle du modèle avec un délai court."""
    import requests

    try:
        response = get(f"{base_url}/health", timeout=1)
        return response.status_code == 200 and response.json().get("model_ready") is True
    except (requests.RequestException, OSError, ValueError, AttributeError):
        return False


def previous_prediction(records, engine, cycle):
    """Retrouve une estimation déjà calculée pour cette fenêtre."""
    return next(
        (row for row in reversed(records) if row["moteur"] == engine and row["cycle"] == cycle),
        None,
    )


def simulation_history(records, engine, cycle, last_cycle, final_rul=None):
    """Prépare seulement les cycles déjà évalués pour le moteur sélectionné."""
    visible = [row for row in records if row["moteur"] == engine and row["cycle"] <= cycle]
    if not visible:
        return pd.DataFrame()
    history = pd.DataFrame(visible).drop_duplicates("cycle", keep="last").sort_values("cycle")
    if final_rul is not None:
        history["rul_actual"] = final_rul + last_cycle - history["cycle"]
        history["error"] = history["rul_cycles"] - history["rul_actual"]
    return history
