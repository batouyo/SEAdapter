from __future__ import annotations

from typing import Any

import torch

from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks, PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, OutputParam

from ..config import DEFAULT_STRENGTHS
from ..trajectory_layout import repeat_over_trajectory


def prepare_strengths_v5(
    strengths: torch.Tensor | float | list[float] | tuple[float, ...],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize arbitrary ordered strength groups to ``[B, K]`` without sorting."""

    values = torch.as_tensor(strengths, device=device, dtype=torch.float32)
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim == 1:
        values = values.unsqueeze(0).expand(batch_size, -1).contiguous()
    elif values.ndim != 2 or values.shape[0] != batch_size:
        raise ValueError("strengths must be [K] or [B, K] matching the image batch.")
    if values.shape[1] < 1 or not torch.isfinite(values).all() or not torch.all((values >= 0) & (values <= 1)):
        raise ValueError("strengths must be a non-empty set of finite values in [0, 1].")
    return values


class TrajectoryExpandInputsStepV5(ModularPipelineBlocks):
    """Vectorizes independent V5 calls over a trajectory dimension.

    The repeated initial latent is the *only* shared generation state.  Each
    flattened branch is a normal Flux batch item and no model module receives
    features from another strength.
    """

    model_name = "flux-kontext"

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("strengths", default=DEFAULT_STRENGTHS),
            InputParam("num_images_per_prompt", default=1),
            InputParam("latents", required=True, type_hint=torch.Tensor),
            InputParam("image_latents", required=True, type_hint=torch.Tensor),
            InputParam("prompt_embeds", required=True, type_hint=torch.Tensor),
            InputParam("pooled_prompt_embeds", required=True, type_hint=torch.Tensor),
            InputParam("guidance", type_hint=torch.Tensor),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("latents", type_hint=torch.Tensor),
            OutputParam("image_latents", type_hint=torch.Tensor),
            OutputParam("prompt_embeds", type_hint=torch.Tensor),
            OutputParam("pooled_prompt_embeds", type_hint=torch.Tensor),
            OutputParam("guidance", type_hint=torch.Tensor),
            OutputParam("strengths", type_hint=torch.Tensor),
        ]

    @torch.no_grad()
    def __call__(self, components: Any, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        if getattr(block_state, "num_images_per_prompt", 1) != 1:
            raise ValueError("V5 uses strengths for outputs; num_images_per_prompt must equal one.")
        batch_size = block_state.latents.shape[0]
        strengths = prepare_strengths_v5(block_state.strengths, batch_size, block_state.latents.device)
        count = strengths.shape[1]
        block_state.latents = repeat_over_trajectory(block_state.latents, count)
        block_state.image_latents = repeat_over_trajectory(block_state.image_latents, count)
        block_state.prompt_embeds = repeat_over_trajectory(block_state.prompt_embeds, count)
        block_state.pooled_prompt_embeds = repeat_over_trajectory(block_state.pooled_prompt_embeds, count)
        if block_state.guidance is not None:
            block_state.guidance = repeat_over_trajectory(block_state.guidance, count)
        block_state.strengths = strengths
        self.set_block_state(state, block_state)
        return components, state
