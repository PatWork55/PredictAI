"""LSTM unidirectionnel pour les fenêtres FD001."""

from torch import Tensor, nn


class RULLSTM(nn.Module):
    """Lit 30 cycles de 15 capteurs et projette le dernier état caché vers la RUL."""

    def __init__(self) -> None:
        super().__init__()
        self.recurrent = nn.LSTM(
            input_size=15,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.output = nn.Linear(64, 1)

    def forward(self, windows: Tensor) -> Tensor:
        """Retourne une RUL standardisée par fenêtre, y compris pour un lot de taille un."""
        if windows.ndim != 3 or windows.shape[1:] != (30, 15):
            raise ValueError("Format attendu : (taille du lot, 30 cycles, 15 capteurs).")
        _, (hidden, _) = self.recurrent(windows)
        return self.output(hidden[-1]).squeeze(-1)
