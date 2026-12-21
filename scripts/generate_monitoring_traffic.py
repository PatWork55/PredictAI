"""Génère des requêtes HTTP de démonstration depuis les trajectoires FD001 archivées."""

import argparse
import json
import os
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import time

from src.data.loader import load_test


def main() -> int:
    """Envoie un nombre borné de fenêtres historiques à l’API locale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=int, default=20, help="Nombre de prédictions HTTP à envoyer."
    )
    parser.add_argument(
        "--delay", type=float, default=0.1, help="Pause entre deux requêtes, en secondes."
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("PREDICTAI_API_URL", "http://127.0.0.1:8000"),
        help="Adresse locale du service FastAPI.",
    )
    args = parser.parse_args()
    if not 1 <= args.requests <= 1000 or args.delay < 0:
        parser.error("--requests doit être entre 1 et 1000 et --delay doit être positif ou nul.")
    if urlparse(args.api_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Le trafic de démonstration est réservé à une API locale.")

    with urlopen(f"{args.api_url.rstrip('/')}/model", timeout=5) as response:
        model = json.load(response)
    sensors = model["sensors"]
    trajectories = load_test("FD001")
    windows = [
        group.tail(30)
        for _, group in trajectories.groupby("engine_id", sort=True)
        if len(group) >= 30
    ]
    if not windows:
        raise RuntimeError("Aucun moteur FD001 ne contient 30 cycles exploitables.")

    print(
        "Trafic simulé de démonstration : mesures historiques NASA C-MAPSS FD001, "
        "sans capteur temps réel et sans utilisation des vraies cibles RUL."
    )
    for index in range(args.requests):
        window = windows[index % len(windows)]
        payload = {
            "cycles": [
                {
                    "cycle": int(row.cycle),
                    "sensors": {name: float(row[name]) for name in sensors},
                }
                for _, row in window.iterrows()
            ]
        }
        request = Request(
            f"{args.api_url.rstrip('/')}/predict",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            if response.status != 200:
                raise RuntimeError(f"Réponse inattendue de l’API : HTTP {response.status}.")
        if args.delay:
            time.sleep(args.delay)
    print(f"{args.requests} requêtes de démonstration envoyées.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
