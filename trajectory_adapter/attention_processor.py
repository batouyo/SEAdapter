from __future__ import annotations

import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

from .mv_style_trajectory_attention import MVStyleTrajectoryAttention
from .strength_conditioning import StrengthConditioningResidual
from .trajectory_layout import unflatten_trajectory, validate_trajectory_strengths


class TrajectoryPassthroughFluxAttnProcessor:
    """Accept trajectory kwargs while preserving the native Flux calculation."""

    def __init__(self) -> None:
        self.base_processor = FluxAttnProcessor()

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        trajectory_strengths: torch.Tensor | None = None,
        trajectory_edit_mask: torch.Tensor | None = None,
        trajectory_target_token_count: int | None = None,
        trajectory_text_token_count: int | None = None,
        trajectory_record_diagnostics: bool = False,
    ):
        return self.base_processor(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)


class TrajectoryFluxAttnProcessor(nn.Module):
    """V2 adapter processor for one selected *dual-stream* Flux block.

    The original Flux processor runs first and is never altered.  The two
    residual paths are added only to the leading target-image token range; the
    following source-image tokens and the separate text stream stay untouched.
    """

    def __init__(
        self,
        source_attention,
        adapter_dim: int,
        num_fourier_frequencies: int,
        enable_cross_strength: bool,
        cross_lora_rank: int,
        cross_alpha_max: float,
    ) -> None:
        super().__init__()
        hidden_size = int(source_attention.query_dim)
        self.base_processor = FluxAttnProcessor()
        self.strength_residual = StrengthConditioningResidual(
            hidden_size=hidden_size,
            adapter_dim=adapter_dim,
            num_fourier_frequencies=num_fourier_frequencies,
        )
        self.cross_strength = (
            MVStyleTrajectoryAttention(
                source_attention=source_attention,
                strength_embedding_dim=adapter_dim,
                lora_rank=cross_lora_rank,
                alpha_max=cross_alpha_max,
            )
            if enable_cross_strength
            else None
        )
        self.last_diagnostics: dict[str, list[float]] | None = None

    @staticmethod
    def _rms_per_strength(tensor: torch.Tensor) -> list[float]:
        values = tensor.detach().float().square().flatten(start_dim=2).mean(dim=-1).sqrt()
        return values.mean(dim=0).cpu().tolist()

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        trajectory_strengths: torch.Tensor | None = None,
        trajectory_edit_mask: torch.Tensor | None = None,
        trajectory_target_token_count: int | None = None,
        trajectory_text_token_count: int | None = None,
        trajectory_record_diagnostics: bool = False,
    ):
        base_output = self.base_processor(
            attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb
        )
        if trajectory_strengths is None:
            return base_output
        if encoder_hidden_states is None:
            raise ValueError("V2 trajectory processor can only run inside Flux dual-stream attention blocks.")
        validate_trajectory_strengths(trajectory_strengths)
        trajectory_length = trajectory_strengths.shape[1]
        if hidden_states.shape[0] != trajectory_strengths.shape[0] * trajectory_length:
            raise ValueError("Flattened attention batch does not match [B, K] strengths.")
        if trajectory_target_token_count is None:
            raise ValueError("trajectory_target_token_count is required when the adapter is active.")
        if not 0 < trajectory_target_token_count <= hidden_states.shape[1]:
            raise ValueError("trajectory_target_token_count must select a non-empty prefix of image tokens.")

        # Kontext packs image tokens as [generated target G, frozen source R].
        # Only G is unflattened and modified by V2.
        target_hidden_states = unflatten_trajectory(
            hidden_states[:, :trajectory_target_token_count], trajectory_length=trajectory_length
        )
        batch_size, _, token_count, _ = target_hidden_states.shape
        if trajectory_edit_mask is None:
            trajectory_edit_mask = torch.ones(
                (batch_size, token_count), device=hidden_states.device, dtype=hidden_states.dtype
            )
        if trajectory_edit_mask.shape != (batch_size, token_count):
            raise ValueError("V2 requires a trajectory-level edit mask with shape [B, target_token_count].")

        strength_embeddings = self.strength_residual.encode(trajectory_strengths)
        strength_residual = self.strength_residual(
            target_hidden_states, trajectory_strengths, strength_embeddings
        )
        if self.cross_strength is None:
            cross_residual = torch.zeros_like(strength_residual)
        else:
            cross_residual = self.cross_strength(
                target_hidden_states,
                trajectory_strengths,
                strength_embeddings,
                trajectory_edit_mask,
            )
        adapter_residual = strength_residual + cross_residual

        if trajectory_record_diagnostics:
            image_output, _ = base_output
            self.last_diagnostics = {
                "strength_rms_per_strength": self._rms_per_strength(strength_residual),
                "cross_rms_per_strength": self._rms_per_strength(cross_residual),
                "total_rms_per_strength": self._rms_per_strength(adapter_residual),
                "base_rms_per_strength": self._rms_per_strength(
                    unflatten_trajectory(image_output[:, :trajectory_target_token_count], trajectory_length)
                ),
            }

        flat_residual = adapter_residual.reshape(
            hidden_states.shape[0], trajectory_target_token_count, hidden_states.shape[-1]
        )
        image_output, context_output = base_output
        image_output = torch.cat(
            [
                image_output[:, :trajectory_target_token_count] + flat_residual,
                image_output[:, trajectory_target_token_count:],
            ],
            dim=1,
        )
        return image_output, context_output
