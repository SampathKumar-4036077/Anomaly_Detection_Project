"""
mlp_autoencoder.py — PyTorch MLP Autoencoder definitions

Model A : Deep MLP   — encoder(2 layers) + decoder(2 layers)
Model B : Shallow MLP — encoder(1 layer)  + decoder(1 layer)
"""

import torch
import torch.nn as nn


class MLPAutoencoder(nn.Module):
    """Model A — Deep MLP Autoencoder.

    Architecture:
        Input  → h1 → h2 (bottleneck)  [encoder]
               → h1 → Output            [decoder]
    """

    def __init__(self, input_dim: int, hidden_ratio: float = 0.5):
        super().__init__()
        h1 = max(16, int(input_dim * hidden_ratio))
        h2 = max(8,  h1 // 2)                   # bottleneck

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2),        nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h2, h1),        nn.ReLU(),
            nn.Linear(h1, input_dim), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ShallowMLPAutoencoder(nn.Module):
    """Model B — Shallow MLP Autoencoder.

    Architecture:
        Input → h (bottleneck)  [encoder]
              → Output           [decoder]
    """

    def __init__(self, input_dim: int, hidden_ratio: float = 0.5):
        super().__init__()
        h = max(8, int(input_dim * hidden_ratio))

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h, input_dim), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
