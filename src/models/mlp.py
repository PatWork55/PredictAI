"""Perceptron multicouche pour les fenêtres FD001."""

from torch import Tensor, nn


class RULMLP(nn.Module):
    """Prédit une RUL standardisée par fenêtre de 30 cycles et 15 capteurs."""

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)  # (lot, 30, 15) → (lot, 450)
        self.hidden1 = nn.Linear(450, 128)  # Combine les 450 mesures en 128 activations.
        self.hidden2 = nn.Linear(128, 64)  # Apprend 64 combinaisons supplémentaires.
        self.activation = nn.ReLU()  # Met les activations négatives à zéro.
        self.output = nn.Linear(64, 1)  # Produit une estimation scalaire standardisée.

    def forward(self, windows: Tensor) -> Tensor:
        """Propage un lot de fenêtres et conserve son axe, même pour un seul exemple."""
        if windows.ndim != 3 or windows.shape[1:] != (30, 15):
            raise ValueError("Format attendu : (taille du lot, 30 cycles, 15 capteurs).")
        values = self.flatten(windows)
        values = self.activation(self.hidden1(values))
        values = self.activation(self.hidden2(values))
        return self.output(values).squeeze(-1)
