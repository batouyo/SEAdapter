from __future__ import annotations

import torch

from diffusers.models import FluxTransformer2DModel
from diffusers.modular_pipelines.flux.denoise import FluxDenoiseLoopWrapper, FluxLoopAfterDenoiser
from diffusers.modular_pipelines.flux.modular_pipeline import FluxModularPipeline
from diffusers.modular_pipelines.modular_pipeline import BlockState, ModularPipelineBlocks, PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec, InputParam, OutputParam


class TrajectoryKontextLoopDenoiserV5(ModularPipelineBlocks):
    """A plain Flux denoising loop with branch-local V5 metadata only."""

    model_name = "flux-kontext"

    @property
    def expected_components(self):
        return [ComponentSpec("transformer", FluxTransformer2DModel)]

    @property
    def inputs(self):
        return [
            InputParam("latents", required=True, type_hint=torch.Tensor),
            InputParam("image_latents", required=True, type_hint=torch.Tensor),
            InputParam("guidance", type_hint=torch.Tensor),
            InputParam("prompt_embeds", required=True, type_hint=torch.Tensor),
            InputParam("pooled_prompt_embeds", required=True, type_hint=torch.Tensor),
            InputParam("txt_ids", required=True, type_hint=torch.Tensor),
            InputParam("img_ids", required=True, type_hint=torch.Tensor),
            InputParam("joint_attention_kwargs"),
            InputParam("strengths", required=True, type_hint=torch.Tensor),
        ]

    @property
    def intermediate_outputs(self):
        return [OutputParam("noise_pred", type_hint=torch.Tensor)]

    @torch.no_grad()
    def __call__(self, components: FluxModularPipeline, block_state: BlockState, i: int, t: torch.Tensor) -> PipelineState:
        target_token_count = block_state.latents.shape[1]
        kwargs = dict(block_state.joint_attention_kwargs or {})
        kwargs.update(
            {
                "trajectory_strengths": block_state.strengths,
                "trajectory_pooled_prompt_embeds": block_state.pooled_prompt_embeds,
                "trajectory_target_token_count": target_token_count,
                "trajectory_record_diagnostics": i == len(components.scheduler.timesteps) - 1,
            }
        )
        latent_model_input = torch.cat([block_state.latents, block_state.image_latents], dim=1)
        timestep = t.expand(block_state.latents.shape[0]).to(block_state.latents.dtype)
        prediction = components.transformer(
            hidden_states=latent_model_input,
            timestep=timestep / 1000,
            guidance=block_state.guidance,
            encoder_hidden_states=block_state.prompt_embeds,
            pooled_projections=block_state.pooled_prompt_embeds,
            joint_attention_kwargs=kwargs,
            txt_ids=block_state.txt_ids,
            img_ids=block_state.img_ids,
            return_dict=False,
        )[0]
        block_state.noise_pred = prediction[:, :target_token_count]
        return components, block_state


class TrajectoryKontextDenoiseStepV5(FluxDenoiseLoopWrapper):
    model_name = "flux-kontext"
    block_classes = [TrajectoryKontextLoopDenoiserV5, FluxLoopAfterDenoiser]
    block_names = ["denoiser", "after_denoiser"]
