from __future__ import annotations

import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor


class TrajectoryPassthroughFluxAttnProcessorV5:
    """Consumes V5 metadata while preserving untouched Flux attention blocks."""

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
        trajectory_pooled_prompt_embeds: torch.Tensor | None = None,
        trajectory_target_token_count: int | None = None,
        trajectory_record_diagnostics: bool = False,
        **kwargs,
    ):
        return self.base_processor(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb, **kwargs)


class TrajectoryFluxDualBlockV5(nn.Module):
    """Independent V5 target-token-only suppression residual for one dual block."""

    def __init__(self, base_block, strength_modulation) -> None:
        super().__init__()
        self.base_block = base_block
        object.__setattr__(self, "strength_modulation", strength_modulation)
        self.last_diagnostics: dict[str, float | list[float]] | None = None

    @staticmethod
    def _rms_per_strength(tensor: torch.Tensor, strengths: torch.Tensor) -> list[float]:
        # The first dimension is the flattened [B, K] batch.  A 1-D strength
        # input is a normal independent batch and is reported item-by-item.
        values = tensor.detach().float().square().flatten(start_dim=1).mean(dim=-1).sqrt()
        if strengths.ndim == 2:
            batch_size, count = strengths.shape
            return values.reshape(batch_size, count).mean(dim=0).cpu().tolist()
        return values.cpu().tolist()

    def forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None):
        trajectory_kwargs = dict(joint_attention_kwargs or {})
        strengths = trajectory_kwargs.pop("trajectory_strengths", None)
        pooled_prompt_embeds = trajectory_kwargs.pop("trajectory_pooled_prompt_embeds", None)
        target_token_count = trajectory_kwargs.pop("trajectory_target_token_count", None)
        record_diagnostics = bool(trajectory_kwargs.pop("trajectory_record_diagnostics", False))
        if strengths is None:
            return self.base_block(hidden_states, encoder_hidden_states, temb, image_rotary_emb, trajectory_kwargs)
        if pooled_prompt_embeds is None or target_token_count is None:
            raise ValueError("V5 requires pooled prompt embeddings and target-token boundary.")
        if not 0 < int(target_token_count) <= hidden_states.shape[1]:
            raise ValueError("trajectory_target_token_count must select target-image tokens.")
        if pooled_prompt_embeds.shape[0] != hidden_states.shape[0]:
            raise ValueError("V5 pooled prompt embeddings must match the flattened Flux batch.")

        block = self.base_block
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.norm1(hidden_states, emb=temb)
        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = block.norm1_context(
            encoder_hidden_states, emb=temb
        )
        attention_outputs = block.attn(
            norm_hidden_states, norm_encoder_hidden_states, image_rotary_emb=image_rotary_emb, **trajectory_kwargs
        )
        if len(attention_outputs) == 2:
            attn_output, context_attn_output = attention_outputs
            ip_attn_output = None
        else:
            attn_output, context_attn_output, ip_attn_output = attention_outputs

        deltas = self.strength_modulation(
            strengths, pooled_prompt_embeds, temb, flattened_batch=hidden_states.shape[0]
        )
        delta_gate_msa, delta_shift_mlp, delta_scale_mlp, delta_gate_mlp = deltas
        target_count = int(target_token_count)

        native_attention_update = gate_msa.unsqueeze(1) * attn_output
        suppression_attention_update = delta_gate_msa.unsqueeze(1) * attn_output[:, :target_count]
        native_attention_update[:, :target_count] = (
            native_attention_update[:, :target_count] + suppression_attention_update
        )
        hidden_states = hidden_states + native_attention_update

        raw_mlp_input = block.norm2(hidden_states)
        mlp_input = raw_mlp_input * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        target_mlp_delta = raw_mlp_input[:, :target_count] * delta_scale_mlp.unsqueeze(1) + delta_shift_mlp.unsqueeze(1)
        mlp_input[:, :target_count] = mlp_input[:, :target_count] + target_mlp_delta
        ff_output = block.ff(mlp_input)
        native_ff_update = gate_mlp.unsqueeze(1) * ff_output
        suppression_ff_update = delta_gate_mlp.unsqueeze(1) * ff_output[:, :target_count]
        native_ff_update[:, :target_count] = native_ff_update[:, :target_count] + suppression_ff_update
        hidden_states = hidden_states + native_ff_update
        if ip_attn_output is not None:
            hidden_states = hidden_states + ip_attn_output
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        # Context/source/text stream is exactly native Flux: V5 never writes it.
        context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output
        norm_encoder_hidden_states = block.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * block.ff_context(norm_encoder_hidden_states)
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        if record_diagnostics:
            self.last_diagnostics = {
                "native_attention_rms_per_strength": self._rms_per_strength(
                    gate_msa.unsqueeze(1) * attn_output[:, :target_count], strengths
                ),
                "adapter_attention_rms_per_strength": self._rms_per_strength(suppression_attention_update, strengths),
                "native_ff_rms_per_strength": self._rms_per_strength(
                    gate_mlp.unsqueeze(1) * ff_output[:, :target_count], strengths
                ),
                "adapter_ff_rms_per_strength": self._rms_per_strength(suppression_ff_update, strengths),
            }
        return encoder_hidden_states, hidden_states
