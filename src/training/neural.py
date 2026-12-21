"""Entraînement supervisé sur CPU et évaluation des réseaux FD001."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 10
    cpu_threads: int = 1


@dataclass(frozen=True)
class TargetScaling:
    mean: float
    scale: float

    @classmethod
    def fit(cls, y: np.ndarray):
        """Calcule les deux statistiques de population sur les cibles d'entraînement."""
        scale = float(y.std(dtype=np.float64))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Les cibles d’entraînement doivent avoir une variance positive.")
        return cls(float(y.mean(dtype=np.float64)), scale)

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean) / self.scale

    def inverse(self, y: Tensor) -> Tensor:
        return y * self.scale + self.mean


def make_loader(X, y, scaling: TargetScaling, config: TrainingConfig, *, shuffle=False):
    """Associe fenêtres et cibles float32 et mélange uniquement l'entraînement."""
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(scaling.transform(y), dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle, generator=generator)


@torch.inference_mode()
def evaluate(model, loader, loss_fn, scaling: TargetScaling):
    """Calcule la MSE standardisée et les prédictions ramenées en cycles."""
    model.eval()
    loss_sum = 0.0
    predictions = []
    for windows, targets in loader:
        outputs = model(windows)
        loss_sum += loss_fn(outputs, targets).item() * len(targets)
        predictions.append(scaling.inverse(outputs).clamp_min(0))
    return loss_sum / len(loader.dataset), torch.cat(predictions).numpy()


def fit_network(
    model_factory,
    train_loader,
    val_loader,
    val_cycles,
    scaling: TargetScaling,
    config: TrainingConfig,
):
    """Retient les poids de l'époque ayant la plus faible RMSE exhaustive."""
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    model = model_factory()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_rmse = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for windows, targets in train_loader:
            optimizer.zero_grad()  # Efface les gradients du lot précédent.
            outputs = model(windows)  # Appelle forward et construit le graphe de calcul.
            loss = loss_fn(outputs, targets)  # Mesure l'erreur quadratique du lot.
            loss.backward()  # Calcule le gradient de la loss pour chaque paramètre.
            optimizer.step()  # Adam actualise les poids avec ces gradients.
            train_loss_sum += loss.item() * len(targets)

        validation_loss, predictions = evaluate(model, val_loader, loss_fn, scaling)
        rmse = float(np.sqrt(np.mean((predictions - val_cycles) ** 2)))
        if not np.isfinite(rmse):
            raise RuntimeError(f"RMSE non finie à l’époque {epoch}.")
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / len(train_loader.dataset),
                "validation_loss": validation_loss,
                "validation_rmse": rmse,
            }
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_epoch = epoch
            best_state = {
                name: value.detach().clone() for name, value in model.state_dict().items()
            }
        if epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch
