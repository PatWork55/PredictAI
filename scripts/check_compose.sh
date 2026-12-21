#!/usr/bin/env bash
# Vérifie le trajet HTTP interne sur le MLP officiel, depuis le dashboard.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
artifacts="$(docker compose config --environment | sed -n 's/^PREDICTAI_ARTIFACTS_DIR=//p')"
docker compose exec -T dashboard python -c '
import csv
import json
import math
import os
from pathlib import Path
import sys
import urllib.request

from dashboard.simulation import build_payload
from src.data.loader import load_test

url = os.environ["PREDICTAI_API_URL"].rstrip("/")
def get(path):
    with urllib.request.urlopen(url + path, timeout=5) as response:
        return json.load(response)
assert get("/health")["model_ready"] is True
model = get("/model")
assert model["architecture"] == "MLP" and len(model["sensors"]) == 15
row = next(row for row in csv.DictReader(sys.stdin)
           if row["model"] == "mlp" and row["engine_id"] == "78")
end = int(row["last_cycle"])
payload = build_payload(load_test("FD001").query("engine_id == 78"), end, model["sensors"])
request = urllib.request.Request(url + "/predict", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=10) as response:
    actual = json.load(response)
assert actual["last_cycle"] == end
assert math.isclose(actual["rul_cycles"], float(row["prediction"]), rel_tol=0, abs_tol=1e-4)
with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=5) as response:
    assert response.status == 200
from PIL import Image
for stem in ("engine_hero", "engine_cutaway", "temperature_sensor", "pressure_sensor", "turbine", "compressor", "fan"):
    with Image.open(Path("dashboard/assets/images") / (stem + ".webp")) as image:
        image.load()
print("API via le DNS interne, prédiction FD001, santé Streamlit et sept WebP vérifiés.")
' < "${artifacts:-artifacts}/fd001_final_evaluation/predictions.csv"
