from dataclasses import dataclass

import torch

from diffusers.utils import BaseOutput


@dataclass
class FluxKontextTrajectoryV3Output(BaseOutput):
    images: list[list]
    strengths: tuple[float, ...]
    edit_activation: torch.Tensor | None = None
    edit_support: torch.Tensor | None = None
