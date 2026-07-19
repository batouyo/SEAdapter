from __future__ import annotations

import math

import torch
from torch import nn

from .strength_gate import MonotonicSuppressionGate, flatten_strengths


class LowFrequencyScalarEncoding(nn.Module):
    """Small, low-frequency coordinate encoding for a continuous scalar."""

    def __init__(self, embedding_dim: int, num_frequencies: int) -> None:
        super().__init__()
        frequencies = torch.arange(1, num_frequencies + 1, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        feature_dim = 1 + 2 * num_frequencies
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, suppression: torch.Tensor) -> torch.Tensor:
        if suppression.ndim != 1:
            raise ValueError("suppression must have shape [M].")
        coordinate = suppression.float().unsqueeze(-1)
        if self.frequencies.numel():
            angles = math.pi * coordinate * self.frequencies
            features = torch.cat([coordinate, angles.sin(), angles.cos()], dim=-1)
        else:
            features = coordinate
        return self.projection(features.to(dtype=self.projection[0].weight.dtype))


class StrengthConditionEncoder(nn.Module):
    """Combines scalar, pooled instruction, and Flux time/text conditioning."""

    def __init__(self, adapter_dim: int, pooled_projection_dim: int, temb_dim: int, num_scalar_frequencies: int) -> None:
        super().__init__()
        self.scalar = LowFrequencyScalarEncoding(adapter_dim, num_scalar_frequencies)
        self.pooled_projection = nn.Linear(pooled_projection_dim, adapter_dim)
        self.temb_projection = nn.Linear(temb_dim, adapter_dim)
        self.fuse = nn.Sequential(
            nn.SiLU(),
            nn.Linear(adapter_dim, adapter_dim),
            nn.SiLU(),
        )

    def forward(self, suppression: torch.Tensor, pooled_prompt_embeds: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        if pooled_prompt_embeds.ndim != 2 or temb.ndim != 2:
            raise ValueError("pooled_prompt_embeds and temb must be matrices.")
        if pooled_prompt_embeds.shape[0] != suppression.numel() or temb.shape[0] != suppression.numel():
            raise ValueError("All V5 conditioning inputs must have the same flattened batch.")
        scalar = self.scalar(suppression)
        pooled = self.pooled_projection(pooled_prompt_embeds.to(dtype=self.pooled_projection.weight.dtype))
        time_text = self.temb_projection(temb.to(dtype=self.temb_projection.weight.dtype))
        return self.fuse(scalar + pooled + time_text)


class TargetStrengthSuppressionModulation(nn.Module):
    """Zero-initialized target-token AdaLN residuals for one Flux dual block.

    The residual is gated by an explicitly monotone suppression gate.  It never
    writes to source-image or text tokens; the dual-block wrapper applies the
    returned values only to the target slice.
    """

    def __init__(
        self,
        adapter_dim: int,
        hidden_size: int,
        pooled_projection_dim: int,
        temb_dim: int,
        num_scalar_frequencies: int,
        knot_count: int,
        limit: float,
    ) -> None:
        super().__init__()
        self.limit = float(limit)
        self.condition_encoder = StrengthConditionEncoder(
            adapter_dim, pooled_projection_dim, temb_dim, num_scalar_frequencies
        )
        self.monotonic_gate = MonotonicSuppressionGate(adapter_dim, knot_count)
        self.output_projection = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim),
            nn.SiLU(),
            nn.Linear(adapter_dim, 4 * hidden_size),
        )
        nn.init.zeros_(self.output_projection[-1].weight)
        nn.init.zeros_(self.output_projection[-1].bias)

    def forward(
        self,
        strengths: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        temb: torch.Tensor,
        flattened_batch: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_strengths, _ = flatten_strengths(strengths, flattened_batch)
        suppression = 1.0 - flat_strengths.to(dtype=temb.dtype)
        context = self.condition_encoder(suppression, pooled_prompt_embeds, temb)
        gate = self.monotonic_gate(suppression, context)
        deltas = self.output_projection(context).tanh().mul(self.limit).mul(gate.unsqueeze(-1))
        return deltas.chunk(4, dim=-1)
