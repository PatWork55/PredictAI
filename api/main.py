"""API de démonstration du MLP FD001."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

from api.inference import ARTIFACTS, Predictor
from api.monitoring import (
    MODEL_READY,
    RequestMetricsMiddleware,
)
from api.schemas import PredictionRequest, PredictionResponse


logger = logging.getLogger(__name__)


def create_app(artifacts: Path = ARTIFACTS) -> FastAPI:
    """Charge le modèle une fois et expose un état dégradé si le chargement échoue."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            torch.set_num_threads(1)
            app.state.predictor = Predictor.load(artifacts)
        except Exception:
            logger.exception("Impossible de charger les artefacts du MLP FD001.")
        MODEL_READY.set(float(app.state.predictor is not None))
        yield

    app = FastAPI(title="PredictAI", version="1.0", lifespan=lifespan)
    app.add_middleware(RequestMetricsMiddleware)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, exc):
        # Exclut les valeurs brutes du diagnostic, y compris NaN et les infinis.
        details = [{key: error[key] for key in ("loc", "type", "msg")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    def require_predictor(request: Request) -> Predictor:
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, "Les artefacts du modèle sont indisponibles.")
        return predictor

    @app.get("/health")
    def health(request: Request):
        ready = request.app.state.predictor is not None
        MODEL_READY.set(float(ready))
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ok" if ready else "degraded", "model_ready": ready},
        )

    @app.get("/model")
    def model(request: Request):
        return require_predictor(request).info

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        predictor = require_predictor(request)
        try:
            rul = predictor.predict(payload.measurements(predictor.sensors))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return PredictionResponse(
            rul_cycles=rul,
            model_version=predictor.info["version"],
            last_cycle=payload.cycles[-1].cycle,
        )

    app.mount("/metrics", make_asgi_app())
    return app


app = create_app()
