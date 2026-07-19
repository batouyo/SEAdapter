from __future__ import annotations

import numpy as np
import torch

from diffusers.modular_pipelines.flux.decoders import FluxDecodeStep
from diffusers.modular_pipelines.flux.encoders import FluxTextEncoderStep
from diffusers.modular_pipelines.flux.modular_blocks_flux_kontext import (
    FluxKontextAutoBeforeDenoiseStep,
    FluxKontextAutoInputStep,
    FluxKontextAutoVaeEncoderStep,
)
from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks, PipelineState, SequentialPipelineBlocks
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, InsertableDict, OutputParam

from .pipeline_denoise import TrajectoryKontextDenoiseStepV5
from .pipeline_inputs import TrajectoryExpandInputsStepV5


class TrajectoryOutputStepV5(ModularPipelineBlocks):
    """Restore the user-visible [B][K] grouping without inventing a Gate."""

    model_name = "flux-kontext"

    @property
    def inputs(self):
        return [InputParam("images", required=True), InputParam("strengths", required=True, type_hint=torch.Tensor)]

    @property
    def intermediate_outputs(self):
        return [OutputParam("images"), OutputParam("strengths", type_hint=torch.Tensor)]

    @torch.no_grad()
    def __call__(self, components, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        batch_size, count = block_state.strengths.shape
        if isinstance(block_state.images, list):
            block_state.images = [block_state.images[i * count : (i + 1) * count] for i in range(batch_size)]
        elif isinstance(block_state.images, (torch.Tensor, np.ndarray)):
            block_state.images = block_state.images.reshape(batch_size, count, *block_state.images.shape[1:])
        else:
            raise TypeError(f"Unsupported decoded image type: {type(block_state.images)}")
        self.set_block_state(state, block_state)
        return components, state


class FluxKontextTrajectoryV5CoreStep(SequentialPipelineBlocks):
    model_name = "flux-kontext"
    block_classes = [
        FluxKontextAutoInputStep,
        FluxKontextAutoBeforeDenoiseStep,
        TrajectoryExpandInputsStepV5,
        TrajectoryKontextDenoiseStepV5,
    ]
    block_names = ["input", "before_denoise", "expand_trajectory", "denoise"]


TRAJECTORY_V5_BLOCKS = InsertableDict(
    [
        ("text_encoder", FluxTextEncoderStep()),
        ("vae_encoder", FluxKontextAutoVaeEncoderStep()),
        ("denoise", FluxKontextTrajectoryV5CoreStep()),
        ("decode", FluxDecodeStep()),
        ("trajectory_output", TrajectoryOutputStepV5()),
    ]
)


class FluxKontextTrajectoryV5AutoBlocks(SequentialPipelineBlocks):
    model_name = "flux-kontext"
    block_classes = TRAJECTORY_V5_BLOCKS.values()
    block_names = TRAJECTORY_V5_BLOCKS.keys()
    _workflow_map = {"image_conditioned": {"image": True, "prompt": True}}

    @property
    def outputs(self):
        return [OutputParam("images"), OutputParam("strengths")]
