from dataclasses import dataclass

import torch

from diffusers.utils import BaseOutput


@dataclass
class FluxKontextTrajectoryOutput(BaseOutput):
    images: list[list]
    strengths: tuple[float, ...]
    edit_mask: torch.Tensor | None = None
