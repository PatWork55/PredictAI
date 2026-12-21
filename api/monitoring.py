"""Métriques Prometheus à faible cardinalité pour l’API PredictAI."""

from time import perf_counter

from prometheus_client import Counter, Gauge, Histogram


HTTP_REQUESTS = Counter(
    "predictai_http_requests_total",
    "Nombre de requêtes HTTP reçues par PredictAI, hors scrapes Prometheus.",
    ("method", "route", "status"),
)
HTTP_REQUEST_DURATION = Histogram(
    "predictai_http_request_duration_seconds",
    "Durée totale des requêtes HTTP, sérialisation comprise.",
    ("method", "route"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
PREDICTIONS = Counter(
    "predictai_predictions_total",
    "Nombre de requêtes de prédiction terminées selon leur résultat HTTP.",
    ("result",),
)
MODEL_INFERENCE_DURATION = Histogram(
    "predictai_model_inference_duration_seconds",
    "Durée de l’appel au MLP uniquement, hors traitement HTTP.",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
MODEL_READY = Gauge(
    "predictai_api_model_ready",
    "Vaut 1 si le modèle MLP est chargé et disponible dans le processus API, sinon 0.",
)


class RequestMetricsMiddleware:
    """Mesure la requête ASGI jusqu’à l’envoi complet de sa réponse."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        status = 500

        async def record_response(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, record_response)
        finally:
            path = scope.get("path", "")
            if path != "/metrics":
                route = getattr(scope.get("route"), "path", "unmatched")
                method = scope.get("method", "OTHER")
                if method not in {
                    "GET",
                    "POST",
                    "PUT",
                    "PATCH",
                    "DELETE",
                    "HEAD",
                    "OPTIONS",
                }:
                    method = "OTHER"
                HTTP_REQUESTS.labels(method, route, str(status)).inc()
                HTTP_REQUEST_DURATION.labels(method, route).observe(perf_counter() - started)
                if path == "/predict":
                    result = "success" if 200 <= status < 400 else "error"
                    PREDICTIONS.labels(result).inc()
