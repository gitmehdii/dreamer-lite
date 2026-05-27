"""
Encoder and Decoder networks for Dreamer-Lite.

Encoder : observation (image) → embedding
Decoder : latent state (h, z) → reconstructed observation + reward prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """
    CNN encoder: maps a (C, H, W) image to a flat embedding vector.
    Uses strided convolutions (no pooling) following DreamerV2 design.
    """

    def __init__(self, in_channels: int = 3, embed_dim: int = 128, depth: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, depth,     4, stride=2), nn.ELU(),   # 64→31
            nn.Conv2d(depth,      depth * 2,  4, stride=2), nn.ELU(),   # 31→14
            nn.Conv2d(depth * 2,  depth * 4,  4, stride=2), nn.ELU(),   # 14→6
            nn.Conv2d(depth * 4,  depth * 8,  4, stride=2), nn.ELU(),   # 6→2
            nn.Flatten(),
        )
        # Probe output size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 64, 64)
            cnn_out = self.net(dummy).shape[-1]

        self.proj = nn.Linear(cnn_out, embed_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, C, H, W) in [0, 1] → embed: (B, embed_dim)"""
        x = self.net(obs)
        return self.proj(x)


class Decoder(nn.Module):
    """
    Transposed-CNN decoder: latent state → reconstructed image.
    Input is the concatenation of deterministic h and stochastic z.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        out_channels: int = 3,
        depth: int = 32,
    ):
        super().__init__()
        self.proj = nn.Linear(hidden_dim + latent_dim, depth * 32)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(depth * 32, depth * 4, 5, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth * 4,  depth * 2, 5, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth * 2,  depth,     6, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth,      out_channels, 6, stride=2),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        h: (B, hidden_dim), z: (B, latent_dim)
        Returns reconstructed image (B, C, H, W) with sigmoid activation.
        """
        x = self.proj(torch.cat([h, z], dim=-1))
        x = x.view(x.shape[0], -1, 1, 1)
        return torch.sigmoid(self.net(x))


class RewardPredictor(nn.Module):
    """MLP predicting scalar reward from latent state (h, z)."""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, z], dim=-1)).squeeze(-1)


class ContinuePredictor(nn.Module):
    """Binary predictor: is the episode still running? (1 - done)"""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Returns logits; apply sigmoid for probability."""
        return self.net(torch.cat([h, z], dim=-1)).squeeze(-1)
