#!/usr/bin/env bash
# Vérifie les métriques collectées et les ressources Grafana provisionnées.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

docker compose --profile monitoring exec -T api python -c '
from urllib.request import urlopen
body = urlopen("http://127.0.0.1:8000/metrics", timeout=5).read().decode()
assert "predictai_http_requests_total" in body
assert "predictai_model_inference_duration_seconds" in body
assert "process_cpu_seconds_total" in body
assert "process_resident_memory_bytes" in body
'
docker compose --profile monitoring exec -T prometheus \
    promtool check config /etc/prometheus/prometheus.yml
docker compose --profile monitoring exec -T prometheus \
    promtool check rules /etc/prometheus/rules/predictai.yml

python3 - <<'PY'
import base64
import json
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

configuration = json.loads(
    subprocess.run(
        ["docker", "compose", "--profile", "monitoring", "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
)


def local_url(service):
    published = configuration["services"][service]["ports"][0]["published"]
    return f"http://127.0.0.1:{published}"


prometheus = local_url("prometheus")
grafana = local_url("grafana")
grafana_env = configuration["services"]["grafana"]["environment"]
authorization = base64.b64encode(
    f"{grafana_env['GF_SECURITY_ADMIN_USER']}:{grafana_env['GF_SECURITY_ADMIN_PASSWORD']}".encode()
).decode()


def read_json(url, authenticated=False):
    headers = {"Authorization": f"Basic {authorization}"} if authenticated else {}
    with urlopen(Request(url, headers=headers), timeout=5) as response:
        return json.load(response)


deadline = time.monotonic() + 60
while True:
    try:
        targets = read_json(f"{prometheus}/api/v1/targets")["data"]["activeTargets"]
        target = next(item for item in targets if item["labels"].get("job") == "predictai-api")
        if target["health"] == "up":
            break
    except (URLError, KeyError, StopIteration, json.JSONDecodeError):
        pass
    if time.monotonic() >= deadline:
        raise SystemExit("Prometheus n’a pas collecté de scrape réussi de l’API dans les 60 s.")
    time.sleep(1)

read_json(f"{grafana}/api/health")
dashboard = read_json(
    f"{grafana}/api/dashboards/uid/predictai-monitoring", authenticated=True
)
datasource = read_json(
    f"{grafana}/api/datasources/uid/predictai-prometheus", authenticated=True
)
assert dashboard["dashboard"]["title"] == "PredictAI · Supervision opérationnelle"
assert datasource["url"] == "http://prometheus:9090"
print("Scrape API, règles Prometheus, datasource et dashboard Grafana vérifiés.")
PY
