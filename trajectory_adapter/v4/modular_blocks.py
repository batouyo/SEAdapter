from __future__ import annotations

from diffusers.modular_pipelines.flux.decoders import FluxDecodeStep
from diffusers.modular_pipelines.flux.encoders import FluxTextEncoderStep
from diffusers.modular_pipelines.flux.modular_blocks_flux_kontext import FluxKontextAutoBeforeDenoiseStep, FluxKontextAutoInputStep, FluxKontextAutoVaeEncoderStep
from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks
from diffusers.modular_pipelines.modular_pipeline_utils import InsertableDict, OutputParam

from ..v3.modular_blocks import TrajectoryOutputStepV3
from ..v3.pipeline_inputs import TrajectoryExpandInputsStepV3
from .pipeline_denoise import TrajectoryKontextDenoiseStepV4


class FluxKontextTrajectoryV4CoreStep(SequentialPipelineBlocks):
    model_name = "flux-kontext"
    block_classes = [FluxKontextAutoInputStep, FluxKontextAutoBeforeDenoiseStep, TrajectoryExpandInputsStepV3, TrajectoryKontextDenoiseStepV4]
    block_names = ["input", "before_denoise", "expand_trajectory", "denoise"]


TRAJECTORY_V4_BLOCKS = InsertableDict([
    ("text_encoder", FluxTextEncoderStep()), ("vae_encoder", FluxKontextAutoVaeEncoderStep()),
    ("denoise", FluxKontextTrajectoryV4CoreStep()), ("decode", FluxDecodeStep()), ("trajectory_output", TrajectoryOutputStepV3()),
])


class FluxKontextTrajectoryV4AutoBlocks(SequentialPipelineBlocks):
    model_name = "flux-kontext"
    block_classes = TRAJECTORY_V4_BLOCKS.values()
    block_names = TRAJECTORY_V4_BLOCKS.keys()
    _workflow_map = {"image_conditioned": {"image": True, "prompt": True}}

    @property
    def outputs(self):
        return [OutputParam("images"), OutputParam("strengths"), OutputParam("edit_activation"), OutputParam("edit_support")]
