from __future__ import annotations

import torch
from torch import nn


def flatten_strengths(strengths: torch.Tensor, flattened_batch: int | None = None) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Accept scalar batches ``[B]`` or trajectory batches ``[B, K]``.

    The returned values are flat because Flux sees every strength branch as an
    independent batch item.  ``shape`` is retained for diagnostics/tests.
    """

    if strengths.ndim not in (1, 2):
        raise ValueError("strengths must have shape [B] or [B, K].")
    if not torch.isfinite(strengths).all() or not torch.all((strengths >= 0) & (strengths <= 1)):
        raise ValueError("strengths must be finite values in [0, 1].")
    flat = strengths.reshape(-1)
    if flattened_batch is not None and flat.numel() != flattened_batch:
        raise ValueError("strength count does not match the flattened Flux batch.")
    return flat, tuple(strengths.shape)


class MonotonicSuppressionGate(nn.Module):
    """A prompt/time-conditioned scalar gate that is provably monotone in ``c``.

    For a suppression amount ``c = 1 - s``, the module predicts positive knot
    increments, cumulatively sums them, normalizes the final knot to one, and
    linearly interpolates.  Therefore g(0)=0 and g never decreases as c grows,
    regardless of learned weights or prompt/timestep values.
    """

    def __init__(self, context_dim: int, knot_count: int) -> None:
        super().__init__()
        self.knot_count = int(knot_count)
        self.context_to_increments = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, knot_count - 1),
        )
        # At initialization all knot increments are equal.  This makes g(c)=c
        # while the separately zero-initialized adapter output preserves exact
        # native Flux parity.
        nn.init.zeros_(self.context_to_increments[-1].weight)
        nn.init.zeros_(self.context_to_increments[-1].bias)

    def forward(self, suppression: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if suppression.ndim != 1 or context.ndim != 2 or context.shape[0] != suppression.shape[0]:
            raise ValueError("suppression must be [M] and context must be [M, D].")
        suppression = suppression.clamp(0, 1).to(dtype=context.dtype)
        increments = torch.nn.functional.softplus(self.context_to_increments(context))
        knots = torch.cat([torch.zeros_like(increments[:, :1]), increments.cumsum(dim=-1)], dim=-1)
        knots = knots / knots[:, -1:].clamp_min(torch.finfo(knots.dtype).eps)

        scaled = suppression * (self.knot_count - 1)
        left = scaled.floor().long().clamp(max=self.knot_count - 1)
        right = (left + 1).clamp(max=self.knot_count - 1)
        fraction = (scaled - left.to(scaled.dtype)).unsqueeze(-1)
        left_value = knots.gather(1, left.unsqueeze(-1))
        right_value = knots.gather(1, right.unsqueeze(-1))
        return (left_value + fraction * (right_value - left_value)).squeeze(-1)
