"""Encodeur Transformer pour une fenêtre de 30 cycles observés de FD001."""

import math

import torch
from torch import Tensor, nn


class RULTransformer(nn.Module):
    """Prédit une RUL standardisée à partir du dernier cycle encodé."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(15, 32)
        positions = torch.arange(30, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, 32, 2) * (-math.log(10_000.0) / 32))
        angles = positions * frequencies
        encoding = torch.empty(30, 32)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles.cos()
        self.register_buffer("position_encoding", encoding.unsqueeze(0))

        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.output = nn.Linear(32, 1)

    def forward(self, windows: Tensor) -> Tensor:
        """Encode uniquement les cycles fournis et retourne un scalaire par fenêtre."""
        if windows.ndim != 3 or windows.shape[1:] != (30, 15):
            raise ValueError("Format attendu : (taille du lot, 30 cycles, 15 capteurs).")
        embeddings = self.projection(windows) + self.position_encoding
        # L'attention relie les cycles de cette fenêtre, qui sont tous déjà observés.
        encoded = self.encoder(embeddings)
        return self.output(encoded[:, -1, :]).squeeze(-1)
