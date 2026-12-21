"""Point d'entrée compatible pour l'entraînement du MLP."""

from src.models.mlp import RULMLP
from src.training.neural import TrainingConfig, TargetScaling, fit_network


def fit_mlp(train_loader, val_loader, val_cycles, scaling: TargetScaling, config: TrainingConfig):
    """Retient les poids du MLP selon la RMSE exhaustive."""
    return fit_network(RULMLP, train_loader, val_loader, val_cycles, scaling, config)
