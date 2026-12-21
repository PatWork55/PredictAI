"""Charge et exécute le MLP FD001 figé sur des mesures brutes."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from src.models.mlp import RULMLP
from api.monitoring import MODEL_INFERENCE_DURATION


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / Path(os.environ.get("PREDICTAI_ARTIFACTS_DIR", "artifacts"))
WINDOW_SIZE = 30
SENSOR_COUNT = 15


@dataclass
class Predictor:
    model: RULMLP
    scaler: object
    sensors: tuple[str, ...]
    target_mean: float
    target_scale: float
    info: dict

    @classmethod
    def load(cls, artifacts: str | Path):
        """Relit les artefacts appris et contrôle leur compatibilité."""
        artifacts = Path(artifacts)
        preparation = artifacts / "fd001_preprocessing"
        model_dir = artifacts / "fd001_mlp"
        manifest_path = preparation / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        sensors = tuple(manifest["features"])
        scaler = joblib.load(preparation / "scaler.joblib")
        expected_shape = [WINDOW_SIZE, SENSOR_COUNT]
        if (
            config["input_shape"] != expected_shape
            or manifest["config"]["window_size"] != WINDOW_SIZE
            or len(sensors) != SENSOR_COUNT
            or len(set(sensors)) != SENSOR_COUNT
            or list(sensors) != config["features"]
            or list(sensors) != list(scaler.feature_names_in_)
            or sha256(manifest_path.read_bytes()).hexdigest()
            != config["input_sha256"]["manifest.json"]
        ):
            raise ValueError("Le checkpoint, le manifeste et le scaler sont incompatibles.")
        mean = float(config["target_scaling"]["mean"])
        scale = float(config["target_scaling"]["scale"])
        if not np.isfinite([mean, scale]).all() or scale <= 0:
            raise ValueError("Les paramètres de transformation de la RUL sont invalides.")

        checkpoint = model_dir / "model_state.pt"
        model = RULMLP().cpu()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        model.eval()
        test_metrics = pd.read_csv(artifacts / "fd001_final_evaluation" / "metrics.csv")
        rows = test_metrics.loc[test_metrics.model.eq("mlp")]
        if len(rows) != 1:
            raise ValueError("Les métriques officielles du MLP sont absentes ou ambiguës.")
        official = rows.iloc[0]
        metrics = {name: float(official[name]) for name in ("mae", "rmse", "r2", "nasa_score")}
        if int(official["engines"]) != 100 or not np.isfinite(list(metrics.values())).all():
            raise ValueError("Les métriques officielles du MLP sont invalides.")

        info = {
            "architecture": "MLP",
            "layers": config["layers"],
            "parameters": config["parameters"],
            "version": "fd001-mlp-" + sha256(checkpoint.read_bytes()).hexdigest()[:12],
            "input_shape": expected_shape,
            "sensors": list(sensors),
            "test_metrics": {"dataset": "FD001", "engines": 100, **metrics},
        }
        return cls(model, scaler, sensors, mean, scale, info)

    @torch.inference_mode()
    def predict(self, measurements: list[dict[str, float]]) -> float:
        """Standardise dans l’ordre du manifeste et renvoie la RUL en cycles."""
        values = pd.DataFrame(measurements, columns=self.sensors)
        with np.errstate(over="ignore", invalid="ignore"):
            X = self.scaler.transform(values).astype(np.float32)
        if not np.isfinite(X).all():
            raise ValueError("Les mesures dépassent la plage numérique du modèle.")
        model_input = torch.from_numpy(X).unsqueeze(0)
        started = perf_counter()
        try:
            standardized = self.model(model_input)
        finally:
            MODEL_INFERENCE_DURATION.observe(perf_counter() - started)
        result = (standardized * self.target_scale + self.target_mean).clamp_min(0).item()
        if not np.isfinite(result):
            raise ValueError("Les mesures produisent une prédiction hors de la plage numérique.")
        return result
