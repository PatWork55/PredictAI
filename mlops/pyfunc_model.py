"""Point d’entrée MLflow PyFunc du MLP figé."""

from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch

from api.inference import Predictor
from mlops.inference import predict_windows


class PredictAIRUL(mlflow.pyfunc.PythonModel):
    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        torch.set_num_threads(1)
        self.predictor = Predictor.load(Path(context.artifacts["snapshot"]))

    def predict(
        self, model_input: pd.DataFrame, params: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        return predict_windows(self.predictor, model_input)


mlflow.models.set_model(PredictAIRUL())
