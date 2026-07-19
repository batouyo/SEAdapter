from __future__ import annotations

import copy
import math

import torch
from torch import nn


class _LoRALinear(nn.Module):
    """A trainable low-rank delta on top of a frozen copied projection."""

    def __init__(self, in_features: int, out_features: int, rank: int) -> None:
        super().__init__()
        if rank > min(in_features, out_features):
            raise ValueError("LoRA rank cannot exceed either projection dimension.")
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(hidden_states))


def _frozen_copy(module: nn.Module) -> nn.Module:
    copied = copy.deepcopy(module)
    copied.requires_grad_(False)
    return copied


class MVStyleTrajectoryAttention(nn.Module):
    """A parallel, weight-copied attention branch over the seven strength states.

    The branch receives only target-image tokens. For each spatial position, it
    attends over the strength dimension K, never over text, source-image, other
    spatial positions, or other trajectories.  Its residual is the difference
    between cross-strength context and self context, which makes the branch a
    coordinator instead of a second generator.
    """

    def __init__(
        self,
        source_attention,
        strength_embedding_dim: int,
        lora_rank: int,
        alpha_max: float,
    ) -> None:
        super().__init__()
        if source_attention.pre_only:
            raise ValueError("V2 Cross-Strength can only copy dual-block Flux attention with an output projection.")
        if source_attention.to_out is None or len(source_attention.to_out) == 0:
            raise ValueError("Source attention must expose an image output projection.")
        self.hidden_size = int(source_attention.query_dim)
        self.inner_dim = int(source_attention.inner_dim)
        self.num_heads = int(source_attention.heads)
        self.head_dim = int(source_attention.head_dim)
        self.alpha_max = float(alpha_max)
        if self.inner_dim != self.num_heads * self.head_dim:
            raise ValueError("Flux attention inner_dim must equal heads * head_dim.")

        # These are physical copies, not aliases: their values represent the
        # layer-specific Flux prior at attach time and remain frozen thereafter.
        self.to_query_base = _frozen_copy(source_attention.to_q)
        self.to_key_base = _frozen_copy(source_attention.to_k)
        self.to_value_base = _frozen_copy(source_attention.to_v)
        self.out_base = _frozen_copy(source_attention.to_out[0])
        self.norm_query = _frozen_copy(source_attention.norm_q)
        self.norm_key = _frozen_copy(source_attention.norm_k)

        self.to_query_lora = _LoRALinear(self.hidden_size, self.inner_dim, lora_rank)
        self.to_key_lora = _LoRALinear(self.hidden_size, self.inner_dim, lora_rank)
        self.to_value_lora = _LoRALinear(self.hidden_size, self.inner_dim, lora_rank)
        self.out_lora = _LoRALinear(self.inner_dim, self.hidden_size, lora_rank)

        # Strength labels queries/keys, never values. Therefore strength can
        # choose whom to consult but cannot itself become image content.
        self.query_strength = nn.Linear(strength_embedding_dim, self.inner_dim, bias=False)
        self.key_strength = nn.Linear(strength_embedding_dim, self.inner_dim, bias=False)
        nn.init.zeros_(self.query_strength.weight)
        nn.init.zeros_(self.key_strength.weight)

        self.relative_strength_bias = nn.Sequential(
            nn.Linear(2, strength_embedding_dim),
            nn.SiLU(),
            nn.Linear(strength_embedding_dim, self.num_heads),
        )
        nn.init.zeros_(self.relative_strength_bias[-1].weight)
        nn.init.zeros_(self.relative_strength_bias[-1].bias)

        # alpha=0 gives exact base Flux parity. Unlike a zero output projection,
        # alpha still receives a gradient on the first optimization step.
        self.alpha_unconstrained = nn.Parameter(torch.zeros(()))

    @classmethod
    def local_attention_mask(cls, trajectory_length: int, device: torch.device) -> torch.Tensor:
        indices = torch.arange(trajectory_length, device=device)
        return (indices[:, None] - indices[None, :]).abs() <= 1

    def effective_alpha(self) -> torch.Tensor:
        return self.alpha_unconstrained.tanh() * self.alpha_max

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, trajectory_length, token_count, _ = tensor.shape
        tensor = tensor.view(batch_size, trajectory_length, token_count, self.num_heads, self.head_dim)
        return tensor.permute(0, 2, 3, 1, 4).contiguous()

    def _relative_bias(self, strengths: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # [B, K(query), K(key), 2] -> [B, 1, H, K, K]
        differences = strengths[:, :, None] - strengths[:, None, :]
        features = torch.stack([differences, differences.abs()], dim=-1)
        bias = self.relative_strength_bias(features.to(dtype=self.relative_strength_bias[0].weight.dtype))
        return bias.permute(0, 3, 1, 2).unsqueeze(1).to(dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        strengths: torch.Tensor,
        strength_embeddings: torch.Tensor,
        trajectory_edit_mask: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.ndim != 4:
            raise ValueError("hidden_states must have shape [B, K, N, D].")
        batch_size, trajectory_length, token_count, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {hidden_size}.")
        if strengths.shape != (batch_size, trajectory_length):
            raise ValueError("strengths must have shape [B, K].")
        if strength_embeddings.shape[:2] != strengths.shape:
            raise ValueError("strength_embeddings must start with [B, K].")
        if trajectory_edit_mask.shape != (batch_size, token_count):
            raise ValueError("V2 trajectory_edit_mask must be a trajectory-level tensor with shape [B, N].")

        query = self.to_query_base(hidden_states) + self.to_query_lora(hidden_states)
        key = self.to_key_base(hidden_states) + self.to_key_lora(hidden_states)
        value = self.to_value_base(hidden_states) + self.to_value_lora(hidden_states)
        query = query + self.query_strength(strength_embeddings).unsqueeze(2)
        key = key + self.key_strength(strength_embeddings).unsqueeze(2)

        query = self.norm_query(self._split_heads(query))
        key = self.norm_key(self._split_heads(key))
        value = self._split_heads(value)
        logits = torch.einsum("bnhid,bnhjd->bnhij", query, key) / math.sqrt(self.head_dim)
        logits = logits + self._relative_bias(strengths, logits.dtype)

        global_context = torch.einsum("bnhij,bnhjd->bnhid", logits.softmax(dim=-1), value)
        local_mask = self.local_attention_mask(trajectory_length, hidden_states.device)
        local_logits = logits.masked_fill(
            ~local_mask.view(1, 1, 1, trajectory_length, trajectory_length), torch.finfo(logits.dtype).min
        )
        local_context = torch.einsum("bnhij,bnhjd->bnhid", local_logits.softmax(dim=-1), value)

        # A one-token self attention has weight 1, hence self_context=value.
        # Subtracting it prevents the copied branch from inventing a separate
        # visual update when all strength states already agree.
        keep_delta = global_context - value
        edit_delta = local_context - value
        edit_weight = trajectory_edit_mask[:, :, None, None, None].to(dtype=value.dtype)
        context_delta = (1.0 - edit_weight) * keep_delta + edit_weight * edit_delta
        context_delta = context_delta.permute(0, 3, 1, 2, 4).reshape(
            batch_size, trajectory_length, token_count, self.inner_dim
        )
        # Flux's copied output projection has a learned bias. Applying that
        # bias to a zero *difference* would create content from nothing, so the
        # trajectory branch uses only its linear map. This is exactly equal to
        # out(context) - out(self_context) for a linear output projection.
        residual = torch.nn.functional.linear(context_delta, self.out_base.weight, bias=None)
        residual = residual + self.out_lora(context_delta)
        endpoint_scale = (4.0 * strengths * (1.0 - strengths)).to(dtype=residual.dtype).unsqueeze(-1).unsqueeze(-1)
        return residual * endpoint_scale * self.effective_alpha().to(dtype=residual.dtype)
