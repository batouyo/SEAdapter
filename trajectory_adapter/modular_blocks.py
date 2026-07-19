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

from .pipeline_denoise import TrajectoryKontextDenoiseStep
from .pipeline_inputs import TrajectoryExpandInputsStep


class TrajectoryOutputStep(ModularPipelineBlocks):
    # Keep the base model family name so ModularPipelineBlocks selects the
    # official FluxKontextModularPipeline runtime (which provides derived
    # properties such as vae_scale_factor and num_channels_latents).
    model_name = "flux-kontext"

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("images", required=True),
            InputParam("strengths", required=True, type_hint=torch.Tensor),
            InputParam("trajectory_edit_mask", required=True, type_hint=torch.Tensor),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("images"),
            OutputParam("strengths", type_hint=torch.Tensor),
            OutputParam("edit_mask", type_hint=torch.Tensor),
        ]

    @torch.no_grad()
    def __call__(self, components, state: PipelineState) -> PipelineState:
        block_state = self.get_block_state(state)
        batch_size, trajectory_length = block_state.strengths.shape
        if isinstance(block_state.images, list):
            block_state.images = [
                block_state.images[index * trajectory_length : (index + 1) * trajectory_length]
                for index in range(batch_size)
            ]
        elif isinstance(block_state.images, torch.Tensor):
            block_state.images = block_state.images.reshape(
                batch_size, trajectory_length, *block_state.images.shape[1:]
            )
        elif isinstance(block_state.images, np.ndarray):
            block_state.images = block_state.images.reshape(
                batch_size, trajectory_length, *block_state.images.shape[1:]
            )
        else:
            raise TypeError(f"Unsupported decoded image type: {type(block_state.images)}")
        block_state.edit_mask = block_state.trajectory_edit_mask
        self.set_block_state(state, block_state)
        return components, state


class FluxKontextTrajectoryCoreStep(SequentialPipelineBlocks):
    model_name = "flux-kontext"
    block_classes = [
        FluxKontextAutoInputStep,
        FluxKontextAutoBeforeDenoiseStep,
        TrajectoryExpandInputsStep,
        TrajectoryKontextDenoiseStep,
    ]
    block_names = ["input", "before_denoise", "expand_trajectory", "denoise"]


TRAJECTORY_BLOCKS = InsertableDict(
    [
        ("text_encoder", FluxTextEncoderStep()),
        ("vae_encoder", FluxKontextAutoVaeEncoderStep()),
        ("denoise", FluxKontextTrajectoryCoreStep()),
        ("decode", FluxDecodeStep()),
        ("trajectory_output", TrajectoryOutputStep()),
    ]
)


class FluxKontextTrajectoryAutoBlocks(SequentialPipelineBlocks):
    model_name = "flux-kontext"
    block_classes = TRAJECTORY_BLOCKS.values()
    block_names = TRAJECTORY_BLOCKS.keys()
    _workflow_map = {"image_conditioned": {"image": True, "prompt": True}}

    @property
    def outputs(self) -> list[OutputParam]:
        return [OutputParam("images"), OutputParam("strengths"), OutputParam("edit_mask")]
