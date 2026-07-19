from __future__ import annotations

import math

import torch
from torch import nn


class FourierStrengthEncoder(nn.Module):
    """One shared continuous coordinate system for all V3 layers."""

    def __init__(self, embedding_dim: int, num_frequencies: int = 16) -> None:
        super().__init__()
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.projection = nn.Sequential(
            nn.Linear(1 + 2 * num_frequencies, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, strengths: torch.Tensor) -> torch.Tensor:
        angles = math.pi * strengths.unsqueeze(-1).float() * self.frequencies
        features = torch.cat([strengths.unsqueeze(-1).float(), angles.sin(), angles.cos()], dim=-1)
        return self.projection(features.to(dtype=self.projection[0].weight.dtype))


class TargetStrengthModulation(nn.Module):
    """Target-token AdaLN deltas for one Flux dual block.

    The module deliberately exposes only the four post-attention AdaLN values.
    Modulating attention inputs would let generated target tokens directly alter
    source/text queries in Flux's joint attention.
    """

    def __init__(self, embedding_dim: int, hidden_size: int, limit: float) -> None:
        super().__init__()
        self.limit = float(limit)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, 4 * hidden_size),
        )
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(
        self, strength_embeddings: torch.Tensor, strengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if strength_embeddings.shape[:2] != strengths.shape:
            raise ValueError("strength_embeddings must start with [B, K] matching strengths.")
        endpoint_scale = (1.0 - strengths).to(dtype=strength_embeddings.dtype).unsqueeze(-1)
        deltas = self.projection(strength_embeddings).tanh().mul(self.limit).mul(endpoint_scale)
        return deltas.chunk(4, dim=-1)
