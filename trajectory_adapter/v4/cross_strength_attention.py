from __future__ import annotations

import copy
import math

import torch
from torch import nn

from .cross_schedule import EndpointAnchoredCrossSchedule


class EndpointAnchoredCrossStrengthAttention(nn.Module):
    """Copied Flux attention that reads every strength but writes only reliable interior branches."""

    def __init__(
        self,
        source_attention,
        strength_embedding_dim: int,
        cross_start_sigma: float,
        cross_time_exponent: float,
    ) -> None:
        super().__init__()
        if source_attention.pre_only:
            raise ValueError("V4 Cross-Strength only supports Flux dual-block attention.")
        self.hidden_size = int(source_attention.query_dim)
        self.inner_dim = int(source_attention.inner_dim)
        self.num_heads = int(source_attention.heads)
        self.head_dim = int(source_attention.head_dim)
        if self.inner_dim != self.num_heads * self.head_dim:
            raise ValueError("Flux attention inner_dim must equal heads * head_dim.")

        self.to_query = copy.deepcopy(source_attention.to_q)
        self.to_key = copy.deepcopy(source_attention.to_k)
        self.to_value = copy.deepcopy(source_attention.to_v)
        self.norm_query = copy.deepcopy(source_attention.norm_q)
        self.norm_key = copy.deepcopy(source_attention.norm_k)
        for module in (self.to_query, self.to_key, self.to_value, self.norm_query, self.norm_key):
            module.requires_grad_(True)
        source_output = source_attention.to_out[0]
        self.to_out = nn.Linear(self.inner_dim, self.hidden_size, bias=source_output.bias is not None)
        nn.init.zeros_(self.to_out.weight)
        if self.to_out.bias is not None:
            nn.init.zeros_(self.to_out.bias)

        self.query_strength = nn.Linear(strength_embedding_dim, self.inner_dim, bias=False)
        self.key_strength = nn.Linear(strength_embedding_dim, self.inner_dim, bias=False)
        nn.init.normal_(self.query_strength.weight, std=1e-3)
        nn.init.normal_(self.key_strength.weight, std=1e-3)
        self.relative_strength_bias = nn.Sequential(
            nn.Linear(2, strength_embedding_dim), nn.SiLU(), nn.Linear(strength_embedding_dim, self.num_heads)
        )
        nn.init.zeros_(self.relative_strength_bias[-1].weight)
        nn.init.zeros_(self.relative_strength_bias[-1].bias)
        self.write_schedule = EndpointAnchoredCrossSchedule(cross_start_sigma, cross_time_exponent)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, trajectory_length, token_count, _ = tensor.shape
        tensor = tensor.view(batch_size, trajectory_length, token_count, self.num_heads, self.head_dim)
        return tensor.permute(0, 2, 3, 1, 4).contiguous()

    def _relative_strength_bias(self, strengths: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        differences = strengths[:, :, None] - strengths[:, None, :]
        features = torch.stack([differences, differences.abs()], dim=-1)
        bias = self.relative_strength_bias(features.to(dtype=self.relative_strength_bias[0].weight.dtype))
        return bias.permute(0, 3, 1, 2).unsqueeze(1).to(dtype=dtype)

    @staticmethod
    def neighbour_mask(strengths: torch.Tensor) -> torch.Tensor:
        ranks = strengths.argsort(dim=-1).argsort(dim=-1)
        return (ranks[:, :, None] - ranks[:, None, :]).abs() <= 1

    def forward(
        self,
        hidden_states: torch.Tensor,
        strengths: torch.Tensor,
        sigmas: torch.Tensor,
        strength_embeddings: torch.Tensor,
        edit_activation: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.ndim != 4:
            raise ValueError("hidden_states must have shape [B, K, N, D].")
        batch_size, trajectory_length, token_count, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size or strengths.shape != (batch_size, trajectory_length):
            raise ValueError("V4 Cross received inconsistent trajectory dimensions.")
        if sigmas.shape != strengths.shape or strength_embeddings.shape[:2] != strengths.shape:
            raise ValueError("sigmas and strength embeddings must match [B, K].")
        if edit_activation.shape != (batch_size, trajectory_length, token_count):
            raise ValueError("edit_activation must have shape [B, K, N].")

        query = self.to_query(hidden_states) + self.query_strength(strength_embeddings).unsqueeze(2)
        key = self.to_key(hidden_states) + self.key_strength(strength_embeddings).unsqueeze(2)
        value = self.to_value(hidden_states)
        query = self.norm_query(self._split_heads(query))
        key = self.norm_key(self._split_heads(key))
        value = self._split_heads(value)
        logits = torch.einsum("bnhid,bnhjd->bnhij", query, key) / math.sqrt(self.head_dim)
        logits = logits + self._relative_strength_bias(strengths, logits.dtype)

        activation = edit_activation.permute(0, 2, 1).to(dtype=logits.dtype)
        preserve_compatibility = (1.0 - activation.unsqueeze(-1)) * (1.0 - activation.unsqueeze(-2))
        edit_compatibility = activation.unsqueeze(-1) * activation.unsqueeze(-2)
        edit_compatibility = edit_compatibility * self.neighbour_mask(strengths).unsqueeze(1)
        self_connections = torch.eye(trajectory_length, device=logits.device, dtype=logits.dtype).view(1, 1, trajectory_length, trajectory_length)
        compatibility = (preserve_compatibility + edit_compatibility + self_connections).clamp(max=1.0)
        logits = logits + compatibility.clamp_min(torch.finfo(logits.dtype).tiny).log().unsqueeze(2)

        context = torch.einsum("bnhij,bnhjd->bnhid", logits.softmax(dim=-1), value)
        context = context.permute(0, 3, 1, 2, 4).reshape(batch_size, trajectory_length, token_count, self.inner_dim)
        output = self.to_out(context)
        write_scale = self.write_schedule(strengths, sigmas).to(dtype=output.dtype).unsqueeze(-1).unsqueeze(-1)
        return output * write_scale
