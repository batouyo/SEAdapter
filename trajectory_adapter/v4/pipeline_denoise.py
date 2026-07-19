from __future__ import annotations

import torch

from diffusers.models import AutoencoderKL, FluxTransformer2DModel
from diffusers.modular_pipelines.flux.denoise import FluxDenoiseLoopWrapper, FluxLoopAfterDenoiser
from diffusers.modular_pipelines.flux.modular_pipeline import FluxModularPipeline
from diffusers.modular_pipelines.modular_pipeline import BlockState, ModularPipelineBlocks, PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec, InputParam, OutputParam

from ..trajectory_layout import unflatten_trajectory
from .config import TrajectoryAdapterV4Config
from ..v3.perceptual_gate import VaeTokenPerStrengthGate


class TrajectoryKontextLoopDenoiserV4(ModularPipelineBlocks):
    model_name = "flux-kontext"

    def __init__(self, adapter_config: TrajectoryAdapterV4Config | None = None) -> None:
        super().__init__()
        self.adapter_config = adapter_config or TrajectoryAdapterV4Config()
        self.perceptual_gate = VaeTokenPerStrengthGate(
            self.adapter_config.gate_threshold, self.adapter_config.gate_temperature, self.adapter_config.gate_smoothing_kernel
        )

    @property
    def expected_components(self):
        return [ComponentSpec("transformer", FluxTransformer2DModel), ComponentSpec("vae", AutoencoderKL)]

    @property
    def inputs(self):
        return [
            InputParam("latents", required=True, type_hint=torch.Tensor), InputParam("image_latents", required=True, type_hint=torch.Tensor),
            InputParam("guidance", type_hint=torch.Tensor), InputParam("prompt_embeds", required=True, type_hint=torch.Tensor),
            InputParam("pooled_prompt_embeds", required=True, type_hint=torch.Tensor), InputParam("txt_ids", required=True, type_hint=torch.Tensor),
            InputParam("img_ids", required=True, type_hint=torch.Tensor), InputParam("joint_attention_kwargs"),
            InputParam("strengths", required=True, type_hint=torch.Tensor), InputParam("trajectory_edit_activation", required=True, type_hint=torch.Tensor),
            InputParam("height", required=True, type_hint=int), InputParam("width", required=True, type_hint=int),
        ]

    @property
    def intermediate_outputs(self):
        return [OutputParam("noise_pred", type_hint=torch.Tensor), OutputParam("trajectory_edit_activation", type_hint=torch.Tensor)]

    @torch.no_grad()
    def __call__(self, components: FluxModularPipeline, block_state: BlockState, i: int, t: torch.Tensor) -> PipelineState:
        trajectory_length = block_state.strengths.shape[1]
        target_token_count = block_state.latents.shape[1]
        sigma = components.scheduler.sigmas[i].to(device=block_state.latents.device, dtype=block_state.latents.dtype)
        trajectory_kwargs = dict(block_state.joint_attention_kwargs or {})
        trajectory_kwargs.update({
            "trajectory_strengths": block_state.strengths,
            "trajectory_sigma": torch.full_like(block_state.strengths, float(sigma.item())),
            "trajectory_edit_activation": block_state.trajectory_edit_activation,
            "trajectory_target_token_count": target_token_count,
            "trajectory_record_diagnostics": True,
        })
        latent_model_input = torch.cat([block_state.latents, block_state.image_latents], dim=1)
        timestep = t.expand(block_state.latents.shape[0]).to(block_state.latents.dtype)
        noise_pred = components.transformer(
            hidden_states=latent_model_input, timestep=timestep / 1000, guidance=block_state.guidance,
            encoder_hidden_states=block_state.prompt_embeds, pooled_projections=block_state.pooled_prompt_embeds,
            joint_attention_kwargs=trajectory_kwargs, txt_ids=block_state.txt_ids, img_ids=block_state.img_ids, return_dict=False,
        )[0]
        block_state.noise_pred = noise_pred[:, :target_token_count]
        if i + 1 >= self.adapter_config.gate_initial_steps:
            trajectory_latents = unflatten_trajectory(block_state.latents, trajectory_length)
            trajectory_prediction = unflatten_trajectory(block_state.noise_pred, trajectory_length)
            x0_trajectory = trajectory_latents - sigma * trajectory_prediction
            source_tokens = unflatten_trajectory(block_state.image_latents, trajectory_length)[:, 0]
            dynamic = self.perceptual_gate.activation(
                components.vae, source_tokens, x0_trajectory, (block_state.height, block_state.width), components.vae_scale_factor
            ).to(device=block_state.latents.device, dtype=block_state.latents.dtype)
            dynamic[:, 0] = 0
            decay = self.adapter_config.gate_ema_decay
            block_state.trajectory_edit_activation = decay * block_state.trajectory_edit_activation + (1.0 - decay) * dynamic
        return components, block_state


class TrajectoryKontextDenoiseStepV4(FluxDenoiseLoopWrapper):
    model_name = "flux-kontext"
    block_classes = [TrajectoryKontextLoopDenoiserV4, FluxLoopAfterDenoiser]
    block_names = ["denoiser", "after_denoiser"]
