from __future__ import annotations

import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor


class TrajectoryPassthroughFluxAttnProcessor:
    """Consumes V3 trajectory kwargs while preserving native Flux attention."""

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
        trajectory_edit_activation: torch.Tensor | None = None,
        trajectory_target_token_count: int | None = None,
        trajectory_record_diagnostics: bool = False,
        **kwargs,
    ):
        return self.base_processor(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb, **kwargs)


class TrajectoryFluxDualBlockV3(nn.Module):
    """Flux dual block with target-only AdaLN deltas and parallel strength attention."""

    def __init__(self, base_block, strength_encoder, strength_modulation=None, cross_strength=None) -> None:
        super().__init__()
        self.base_block = base_block
        object.__setattr__(self, "strength_encoder", strength_encoder)
        object.__setattr__(self, "strength_modulation", strength_modulation)
        object.__setattr__(self, "cross_strength", cross_strength)
        self.last_diagnostics: dict[str, list[float]] | None = None

    @staticmethod
    def _rms_per_strength(tensor: torch.Tensor, batch_size: int, trajectory_length: int) -> list[float]:
        values = tensor.reshape(batch_size, trajectory_length, *tensor.shape[1:])
        values = values.detach().float().square().flatten(start_dim=2).mean(dim=-1).sqrt()
        return values.mean(dim=0).cpu().tolist()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        joint_attention_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        trajectory_kwargs = dict(joint_attention_kwargs or {})
        strengths = trajectory_kwargs.pop("trajectory_strengths", None)
        edit_activation = trajectory_kwargs.pop("trajectory_edit_activation", None)
        target_token_count = trajectory_kwargs.pop("trajectory_target_token_count", None)
        record_diagnostics = bool(trajectory_kwargs.pop("trajectory_record_diagnostics", False))
        if strengths is None:
            return self.base_block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=trajectory_kwargs,
            )
        if target_token_count is None:
            raise ValueError("trajectory_target_token_count is required when V3 is active.")
        if hidden_states.shape[0] % strengths.shape[1] != 0:
            raise ValueError("Flattened Flux batch does not match the V3 trajectory length.")
        batch_size = strengths.shape[0]
        trajectory_length = strengths.shape[1]
        if hidden_states.shape[0] != batch_size * trajectory_length:
            raise ValueError("Flattened Flux batch does not match [B, K] strengths.")
        if not 0 < target_token_count <= hidden_states.shape[1]:
            raise ValueError("trajectory_target_token_count must select a non-empty image-token prefix.")
        if edit_activation is None:
            edit_activation = torch.ones(
                batch_size,
                trajectory_length,
                target_token_count,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        if edit_activation.shape != (batch_size, trajectory_length, target_token_count):
            raise ValueError("trajectory_edit_activation must have shape [B, K, target_token_count].")

        block = self.base_block
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.norm1(hidden_states, emb=temb)
        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = block.norm1_context(
            encoder_hidden_states, emb=temb
        )
        attention_outputs = block.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **trajectory_kwargs,
        )
        if len(attention_outputs) == 2:
            attn_output, context_attn_output = attention_outputs
            ip_attn_output = None
        else:
            attn_output, context_attn_output, ip_attn_output = attention_outputs

        strength_embeddings = self.strength_encoder(strengths)
        delta_gate_msa = delta_shift_mlp = delta_scale_mlp = delta_gate_mlp = None
        if self.strength_modulation is not None:
            delta_gate_msa, delta_shift_mlp, delta_scale_mlp, delta_gate_mlp = self.strength_modulation(
                strength_embeddings, strengths
            )
            delta_gate_msa = delta_gate_msa.reshape(batch_size * trajectory_length, -1)
            delta_shift_mlp = delta_shift_mlp.reshape(batch_size * trajectory_length, -1)
            delta_scale_mlp = delta_scale_mlp.reshape(batch_size * trajectory_length, -1)
            delta_gate_mlp = delta_gate_mlp.reshape(batch_size * trajectory_length, -1)

        native_attention_update = gate_msa.unsqueeze(1) * attn_output
        strength_attention_update = torch.zeros_like(native_attention_update[:, :target_token_count])
        if delta_gate_msa is not None:
            strength_attention_update = delta_gate_msa.unsqueeze(1) * attn_output[:, :target_token_count]
            native_attention_update[:, :target_token_count] = (
                native_attention_update[:, :target_token_count] + strength_attention_update
            )

        cross_attention_update = torch.zeros_like(native_attention_update[:, :target_token_count])
        if self.cross_strength is not None:
            target_features = norm_hidden_states[:, :target_token_count].reshape(
                batch_size, trajectory_length, target_token_count, -1
            )
            cross_output = self.cross_strength(target_features, strengths, strength_embeddings, edit_activation)
            cross_attention_update = gate_msa.unsqueeze(1) * cross_output.reshape(
                batch_size * trajectory_length, target_token_count, -1
            )
            native_attention_update[:, :target_token_count] = (
                native_attention_update[:, :target_token_count] + cross_attention_update
            )
        hidden_states = hidden_states + native_attention_update

        raw_mlp_input = block.norm2(hidden_states)
        mlp_input = raw_mlp_input * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        if delta_shift_mlp is not None:
            target_mlp_delta = (
                raw_mlp_input[:, :target_token_count] * delta_scale_mlp.unsqueeze(1) + delta_shift_mlp.unsqueeze(1)
            )
            mlp_input[:, :target_token_count] = mlp_input[:, :target_token_count] + target_mlp_delta
        ff_output = block.ff(mlp_input)
        native_ff_update = gate_mlp.unsqueeze(1) * ff_output
        strength_ff_update = torch.zeros_like(native_ff_update[:, :target_token_count])
        if delta_gate_mlp is not None:
            strength_ff_update = delta_gate_mlp.unsqueeze(1) * ff_output[:, :target_token_count]
            native_ff_update[:, :target_token_count] = native_ff_update[:, :target_token_count] + strength_ff_update
        hidden_states = hidden_states + native_ff_update
        if ip_attn_output is not None:
            hidden_states = hidden_states + ip_attn_output
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output
        norm_encoder_hidden_states = block.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        context_ff_output = block.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        if record_diagnostics:
            self.last_diagnostics = {
                "native_attention_rms_per_strength": self._rms_per_strength(
                    gate_msa.unsqueeze(1) * attn_output[:, :target_token_count], batch_size, trajectory_length
                ),
                "strength_attention_rms_per_strength": self._rms_per_strength(
                    strength_attention_update, batch_size, trajectory_length
                ),
                "cross_attention_rms_per_strength": self._rms_per_strength(
                    cross_attention_update, batch_size, trajectory_length
                ),
                "native_ff_rms_per_strength": self._rms_per_strength(
                    gate_mlp.unsqueeze(1) * ff_output[:, :target_token_count], batch_size, trajectory_length
                ),
                "strength_ff_gate_rms_per_strength": self._rms_per_strength(
                    strength_ff_update, batch_size, trajectory_length
                ),
            }
        return encoder_hidden_states, hidden_states
