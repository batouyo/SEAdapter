from __future__ import annotations

import torch

from diffusers.models import AutoencoderKL, FluxTransformer2DModel
from diffusers.modular_pipelines.flux.denoise import FluxDenoiseLoopWrapper, FluxLoopAfterDenoiser
from diffusers.modular_pipelines.flux.modular_pipeline import FluxModularPipeline
from diffusers.modular_pipelines.modular_pipeline import BlockState, ModularPipelineBlocks, PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec, InputParam, OutputParam

from .config import TrajectoryAdapterConfig
from .perceptual_gate import VaeTokenPerceptualGate
from .trajectory_layout import unflatten_trajectory


class TrajectoryKontextLoopDenoiser(ModularPipelineBlocks):
    model_name = "flux-kontext"

    def __init__(self, adapter_config: TrajectoryAdapterConfig | None = None) -> None:
        super().__init__()
        self.adapter_config = adapter_config or TrajectoryAdapterConfig()
        self.perceptual_gate = VaeTokenPerceptualGate(
            threshold=self.adapter_config.gate_threshold,
            temperature=self.adapter_config.gate_temperature,
            smoothing_kernel=self.adapter_config.gate_smoothing_kernel,
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("transformer", FluxTransformer2DModel), ComponentSpec("vae", AutoencoderKL)]

    @property
    def inputs(self) -> list[InputParam]:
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
            InputParam("trajectory_edit_mask", required=True, type_hint=torch.Tensor),
            InputParam("height", required=True, type_hint=int),
            InputParam("width", required=True, type_hint=int),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("noise_pred", type_hint=torch.Tensor),
            OutputParam("trajectory_edit_mask", type_hint=torch.Tensor),
        ]

    @torch.no_grad()
    def __call__(
        self,
        components: FluxModularPipeline,
        block_state: BlockState,
        i: int,
        t: torch.Tensor,
    ) -> PipelineState:
        trajectory_length = block_state.strengths.shape[1]
        target_token_count = block_state.latents.shape[1]
        latent_model_input = torch.cat([block_state.latents, block_state.image_latents], dim=1)
        trajectory_kwargs = dict(block_state.joint_attention_kwargs or {})
        trajectory_kwargs.update(
            {
                "trajectory_strengths": block_state.strengths,
                "trajectory_edit_mask": block_state.trajectory_edit_mask,
                "trajectory_target_token_count": target_token_count,
                "trajectory_text_token_count": block_state.prompt_embeds.shape[1],
            }
        )
        timestep = t.expand(block_state.latents.shape[0]).to(block_state.latents.dtype)
        noise_pred = components.transformer(
            hidden_states=latent_model_input,
            timestep=timestep / 1000,
            guidance=block_state.guidance,
            encoder_hidden_states=block_state.prompt_embeds,
            pooled_projections=block_state.pooled_prompt_embeds,
            joint_attention_kwargs=trajectory_kwargs,
            txt_ids=block_state.txt_ids,
            img_ids=block_state.img_ids,
            return_dict=False,
        )[0]
        block_state.noise_pred = noise_pred[:, :target_token_count]

        if i + 1 >= self.adapter_config.gate_initial_steps:
            trajectory_latents = unflatten_trajectory(block_state.latents, trajectory_length)
            trajectory_prediction = unflatten_trajectory(block_state.noise_pred, trajectory_length)
            sigma = components.scheduler.sigmas[i].to(
                device=block_state.latents.device, dtype=block_state.latents.dtype
            )
            # Gate support is a property of the whole trajectory, not of the
            # s=1 endpoint alone. A region that only becomes visible at high
            # strength must still route low-strength branches locally.
            x0_trajectory = trajectory_latents - sigma * trajectory_prediction
            source_tokens = unflatten_trajectory(block_state.image_latents, trajectory_length)[:, 0]
            dynamic_gate = self.perceptual_gate.inference_mask(
                components.vae,
                x0_trajectory,
                source_tokens,
                image_size=(block_state.height, block_state.width),
                vae_scale_factor=components.vae_scale_factor,
            ).to(device=block_state.latents.device, dtype=block_state.latents.dtype)
            decay = self.adapter_config.gate_ema_decay
            block_state.trajectory_edit_mask = (
                decay * block_state.trajectory_edit_mask + (1.0 - decay) * dynamic_gate
            )
        return components, block_state


class TrajectoryKontextDenoiseStep(FluxDenoiseLoopWrapper):
    model_name = "flux-kontext"
    block_classes = [TrajectoryKontextLoopDenoiser, FluxLoopAfterDenoiser]
    block_names = ["denoiser", "after_denoiser"]
