from __future__ import annotations

import math

import torch
from torch import nn


class FourierStrengthEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, num_frequencies: int = 16) -> None:
        super().__init__()
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        input_dim = 1 + 2 * num_frequencies
        self.projection = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, strengths: torch.Tensor) -> torch.Tensor:
        angles = math.pi * strengths.unsqueeze(-1).float() * self.frequencies
        features = torch.cat([strengths.unsqueeze(-1).float(), angles.sin(), angles.cos()], dim=-1)
        projection_dtype = self.projection[0].weight.dtype
        return self.projection(features.to(dtype=projection_dtype))


class StrengthConditioningResidual(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        adapter_dim: int,
        num_fourier_frequencies: int = 16,
    ) -> None:
        super().__init__()
        self.embedding = FourierStrengthEmbedding(adapter_dim, num_fourier_frequencies)
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.down = nn.Linear(hidden_size, adapter_dim)
        self.film = nn.Linear(adapter_dim, 2 * adapter_dim)
        self.up = nn.Linear(adapter_dim, hidden_size)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def encode(self, strengths: torch.Tensor) -> torch.Tensor:
        return self.embedding(strengths)

    def forward(
        self,
        hidden_states: torch.Tensor,
        strengths: torch.Tensor,
        strength_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.ndim != 4:
            raise ValueError("hidden_states must have shape [B, K, N, D].")
        if strength_embeddings is None:
            strength_embeddings = self.encode(strengths)
        scale, shift = self.film(strength_embeddings).chunk(2, dim=-1)
        residual = self.down(self.norm(hidden_states))
        residual = residual * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)
        residual = self.up(torch.nn.functional.silu(residual))
        endpoint_scale = (1.0 - strengths.to(dtype=residual.dtype)).unsqueeze(-1).unsqueeze(-1)
        return residual * endpoint_scale
