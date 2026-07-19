from __future__ import annotations

import torch
from torch import nn


class EndpointAnchoredCrossSchedule(nn.Module):
    """Returns the only allowed write strength for V4 Cross residuals."""

    def __init__(self, start_sigma: float, exponent: float) -> None:
        super().__init__()
        self.start_sigma = float(start_sigma)
        self.exponent = float(exponent)

    def forward(self, strengths: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
        if strengths.shape != sigmas.shape:
            raise ValueError("strengths and sigmas must have identical [B, K] shapes.")
        endpoint_scale = 4.0 * strengths * (1.0 - strengths)
        reliable_progress = ((self.start_sigma - sigmas).clamp_min(0.0) / self.start_sigma).pow(self.exponent)
        return endpoint_scale * reliable_progress
