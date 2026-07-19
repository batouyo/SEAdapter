from __future__ import annotations

from typing import Any

import torch

from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks, PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, OutputParam

from .config import DEFAULT_STRENGTHS
from .trajectory_layout import prepare_strengths, repeat_over_trajectory


class TrajectoryExpandInputsStep(ModularPipelineBlocks):
    model_name = "flux-kontext"

    @property
    def description(self) -> str:
        return "Expand one Flux Kontext sample into seven strength branches while preserving identical initial noise."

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
            OutputParam("trajectory_edit_mask", type_hint=torch.Tensor),
        ]

    @torch.no_grad()
    def __call__(self, components: Any, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        # The preceding Kontext input block may consume this public input
        # without preserving it as an intermediate. The wrapper always passes
        # one image per prompt; validate it when the value is still present.
        if getattr(block_state, "num_images_per_prompt", 1) != 1:
            raise ValueError("Trajectory generation requires num_images_per_prompt=1; strengths provide the seven outputs.")
        batch_size = block_state.latents.shape[0]
        strengths = prepare_strengths(
            block_state.strengths,
            batch_size=batch_size,
            device=block_state.latents.device,
            dtype=torch.float32,
        )
        trajectory_length = strengths.shape[1]
        target_token_count = block_state.latents.shape[1]
        block_state.latents = repeat_over_trajectory(block_state.latents, trajectory_length)
        block_state.image_latents = repeat_over_trajectory(block_state.image_latents, trajectory_length)
        block_state.prompt_embeds = repeat_over_trajectory(block_state.prompt_embeds, trajectory_length)
        block_state.pooled_prompt_embeds = repeat_over_trajectory(
            block_state.pooled_prompt_embeds, trajectory_length
        )
        if block_state.guidance is not None:
            block_state.guidance = repeat_over_trajectory(block_state.guidance, trajectory_length)
        block_state.strengths = strengths
        block_state.trajectory_edit_mask = torch.ones(
            (batch_size, target_token_count),
            device=block_state.latents.device,
            dtype=block_state.latents.dtype,
        )
        self.set_block_state(state, block_state)
        return components, state
