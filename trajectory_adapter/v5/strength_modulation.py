from __future__ import annotations

import torch
from torch import nn

from .strength_gate import MonotonicSuppressionGate, flatten_strengths


class StrengthConditionEncoder(nn.Module):
    """Builds a strength-independent residual direction from prompt and time."""

    def __init__(self, adapter_dim: int, pooled_projection_dim: int, temb_dim: int) -> None:
        super().__init__()
        self.pooled_projection = nn.Linear(pooled_projection_dim, adapter_dim)
        self.temb_projection = nn.Linear(temb_dim, adapter_dim)
        self.fuse = nn.Sequential(
            nn.SiLU(),
            nn.Linear(adapter_dim, adapter_dim),
            nn.SiLU(),
        )

    def forward(self, pooled_prompt_embeds: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        if pooled_prompt_embeds.ndim != 2 or temb.ndim != 2:
            raise ValueError("pooled_prompt_embeds and temb must be matrices.")
        if pooled_prompt_embeds.shape[0] != temb.shape[0]:
            raise ValueError("Pooled prompt embeddings and temb must share their batch dimension.")
        pooled = self.pooled_projection(pooled_prompt_embeds.to(dtype=self.pooled_projection.weight.dtype))
        time_text = self.temb_projection(temb.to(dtype=self.temb_projection.weight.dtype))
        return self.fuse(pooled + time_text)


class TargetStrengthSuppressionModulation(nn.Module):
    """Zero-initialized, fixed-direction target-token AdaLN residuals.

    For a fixed prompt and timestep, the residual is exactly
    ``Delta(c, p, t) = g(c | p, t) * R(p, t)`` where ``c = 1 - strength``.
    The direction ``R`` never receives strength; the scalar spline ``g`` is
    monotone with ``g(0) = 0``. The dual-block wrapper applies these values only
    to target-image tokens.
    """

    def __init__(
        self,
        adapter_dim: int,
        hidden_size: int,
        pooled_projection_dim: int,
        temb_dim: int,
        knot_count: int,
        limit: float,
    ) -> None:
        super().__init__()
        self.limit = float(limit)
        self.condition_encoder = StrengthConditionEncoder(adapter_dim, pooled_projection_dim, temb_dim)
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
        base_context = self.condition_encoder(pooled_prompt_embeds, temb)
        base_deltas = self.output_projection(base_context).tanh().mul(self.limit)
        gate = self.monotonic_gate(suppression, base_context)
        # g(0)=0 makes every residual exactly zero at s=1. For fixed p,t,
        # strength can only scale R(p,t); it cannot rotate or otherwise alter it.
        deltas = base_deltas.mul(gate.unsqueeze(-1))
        return deltas.chunk(4, dim=-1)
