from __future__ import annotations

import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor


class TrajectoryPassthroughFluxAttnProcessorV4:
    """Consumes V4 trajectory kwargs while preserving native Flux attention."""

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
        trajectory_sigma: torch.Tensor | None = None,
        trajectory_edit_activation: torch.Tensor | None = None,
        trajectory_target_token_count: int | None = None,
        trajectory_record_diagnostics: bool = False,
        **kwargs,
    ):
        return self.base_processor(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb, **kwargs)


class TrajectoryFluxDualBlockV4(nn.Module):
    """V4 dual block: target-only Strength deltas plus bounded, late Cross residuals."""

    def __init__(self, base_block, strength_encoder, strength_modulation=None, cross_strength=None, cross_max_native_ratio: float = 0.1) -> None:
        super().__init__()
        self.base_block = base_block
        object.__setattr__(self, "strength_encoder", strength_encoder)
        object.__setattr__(self, "strength_modulation", strength_modulation)
        object.__setattr__(self, "cross_strength", cross_strength)
        self.cross_max_native_ratio = float(cross_max_native_ratio)
        self.last_diagnostics: dict[str, list[float]] | None = None

    @staticmethod
    def _rms_per_strength(tensor: torch.Tensor, batch_size: int, trajectory_length: int) -> list[float]:
        values = tensor.reshape(batch_size, trajectory_length, *tensor.shape[1:])
        values = values.detach().float().square().flatten(start_dim=2).mean(dim=-1).sqrt()
        return values.mean(dim=0).cpu().tolist()

    def _limit_cross(self, native: torch.Tensor, cross: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # This is a safety projection, not a learned operation.  Keeping its
        # statistics outside autograd avoids the undefined sqrt derivative at
        # exactly-zero Cross output, which is the required initialization.
        with torch.no_grad():
            epsilon = 1e-6
            native_rms = native.float().square().flatten(start_dim=1).mean(dim=-1).add(epsilon**2).sqrt()
            cross_rms = cross.float().square().flatten(start_dim=1).mean(dim=-1).add(epsilon**2).sqrt()
            ratio = cross_rms / native_rms
            limiter = (self.cross_max_native_ratio / ratio.clamp_min(epsilon)).clamp(max=1.0)
        return cross * limiter.to(dtype=cross.dtype).view(-1, 1, 1), ratio

    def forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None):
        trajectory_kwargs = dict(joint_attention_kwargs or {})
        strengths = trajectory_kwargs.pop("trajectory_strengths", None)
        sigmas = trajectory_kwargs.pop("trajectory_sigma", None)
        edit_activation = trajectory_kwargs.pop("trajectory_edit_activation", None)
        target_token_count = trajectory_kwargs.pop("trajectory_target_token_count", None)
        record_diagnostics = bool(trajectory_kwargs.pop("trajectory_record_diagnostics", False))
        if strengths is None:
            return self.base_block(hidden_states, encoder_hidden_states, temb, image_rotary_emb, trajectory_kwargs)
        if sigmas is None or target_token_count is None:
            raise ValueError("V4 requires trajectory_sigma and trajectory_target_token_count.")
        batch_size, trajectory_length = strengths.shape
        if hidden_states.shape[0] != batch_size * trajectory_length or sigmas.shape != strengths.shape:
            raise ValueError("Flattened Flux batch, strengths, and sigmas must agree.")
        if not 0 < target_token_count <= hidden_states.shape[1]:
            raise ValueError("trajectory_target_token_count must select target image tokens.")
        if edit_activation is None:
            edit_activation = torch.ones(batch_size, trajectory_length, target_token_count, device=hidden_states.device, dtype=hidden_states.dtype)
        if edit_activation.shape != (batch_size, trajectory_length, target_token_count):
            raise ValueError("trajectory_edit_activation must have shape [B, K, N].")

        block = self.base_block
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.norm1(hidden_states, emb=temb)
        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = block.norm1_context(encoder_hidden_states, emb=temb)
        attention_outputs = block.attn(norm_hidden_states, norm_encoder_hidden_states, image_rotary_emb=image_rotary_emb, **trajectory_kwargs)
        if len(attention_outputs) == 2:
            attn_output, context_attn_output = attention_outputs
            ip_attn_output = None
        else:
            attn_output, context_attn_output, ip_attn_output = attention_outputs

        strength_embeddings = self.strength_encoder(strengths)
        delta_gate_msa = delta_shift_mlp = delta_scale_mlp = delta_gate_mlp = None
        if self.strength_modulation is not None:
            deltas = self.strength_modulation(strength_embeddings, strengths)
            delta_gate_msa, delta_shift_mlp, delta_scale_mlp, delta_gate_mlp = [value.reshape(batch_size * trajectory_length, -1) for value in deltas]

        native_attention_update = gate_msa.unsqueeze(1) * attn_output
        strength_attention_update = torch.zeros_like(native_attention_update[:, :target_token_count])
        if delta_gate_msa is not None:
            strength_attention_update = delta_gate_msa.unsqueeze(1) * attn_output[:, :target_token_count]
            native_attention_update[:, :target_token_count] = native_attention_update[:, :target_token_count] + strength_attention_update

        cross_attention_update = torch.zeros_like(native_attention_update[:, :target_token_count])
        raw_cross_ratio = torch.zeros(batch_size * trajectory_length, device=hidden_states.device, dtype=torch.float32)
        if self.cross_strength is not None:
            target_features = norm_hidden_states[:, :target_token_count].reshape(batch_size, trajectory_length, target_token_count, -1)
            cross_output = self.cross_strength(target_features, strengths, sigmas, strength_embeddings, edit_activation)
            raw_cross = gate_msa.unsqueeze(1) * cross_output.reshape(batch_size * trajectory_length, target_token_count, -1)
            cross_attention_update, raw_cross_ratio = self._limit_cross(
                gate_msa.unsqueeze(1) * attn_output[:, :target_token_count], raw_cross
            )
            native_attention_update[:, :target_token_count] = native_attention_update[:, :target_token_count] + cross_attention_update
        hidden_states = hidden_states + native_attention_update

        raw_mlp_input = block.norm2(hidden_states)
        mlp_input = raw_mlp_input * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        if delta_shift_mlp is not None:
            target_mlp_delta = raw_mlp_input[:, :target_token_count] * delta_scale_mlp.unsqueeze(1) + delta_shift_mlp.unsqueeze(1)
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
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * block.ff_context(norm_encoder_hidden_states)
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        if record_diagnostics:
            schedule = self.cross_strength.write_schedule(strengths, sigmas) if self.cross_strength is not None else torch.zeros_like(strengths)
            self.last_diagnostics = {
                "native_attention_rms_per_strength": self._rms_per_strength(gate_msa.unsqueeze(1) * attn_output[:, :target_token_count], batch_size, trajectory_length),
                "strength_attention_rms_per_strength": self._rms_per_strength(strength_attention_update, batch_size, trajectory_length),
                "cross_attention_rms_per_strength": self._rms_per_strength(cross_attention_update, batch_size, trajectory_length),
                "cross_raw_ratio_per_strength": raw_cross_ratio.reshape(batch_size, trajectory_length).mean(dim=0).detach().cpu().tolist(),
                "cross_time_gate_per_strength": schedule.mean(dim=0).detach().float().cpu().tolist(),
                "native_ff_rms_per_strength": self._rms_per_strength(gate_mlp.unsqueeze(1) * ff_output[:, :target_token_count], batch_size, trajectory_length),
                "strength_ff_gate_rms_per_strength": self._rms_per_strength(strength_ff_update, batch_size, trajectory_length),
            }
        return encoder_hidden_states, hidden_states
