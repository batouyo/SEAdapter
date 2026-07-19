from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TrajectoryV3LossOutput:
    loss: torch.Tensor
    flow_loss: torch.Tensor
    preserve_loss: torch.Tensor
    adjacent_loss: torch.Tensor
    endpoint_loss: torch.Tensor
    flow_mse_per_strength: torch.Tensor


def trajectory_v3_flow_matching_loss(
    model_prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    noisy_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    source_tokens: torch.Tensor,
    strengths: torch.Tensor,
    edit_activation: torch.Tensor,
    sigmas: torch.Tensor,
    preserve_weight: float = 0.0,
    adjacent_weight: float = 0.0,
) -> TrajectoryV3LossOutput:
    """Flow loss plus optional Gate-aware preservation and interior velocity losses."""

    if model_prediction.shape != target_velocity.shape or model_prediction.shape != noisy_tokens.shape:
        raise ValueError("Predictions, target velocities, and noisy tokens must have identical [B, K, N, C] shapes.")
    if target_tokens.shape != model_prediction.shape:
        raise ValueError("target_tokens must match prediction shape.")
    if source_tokens.shape != (model_prediction.shape[0], model_prediction.shape[2], model_prediction.shape[3]):
        raise ValueError("source_tokens must have shape [B, N, C].")
    if strengths.shape != model_prediction.shape[:2] or edit_activation.shape != model_prediction.shape[:3]:
        raise ValueError("Strengths and edit_activation must match the trajectory layout.")
    if sigmas.shape != strengths.shape:
        raise ValueError("sigmas must have shape [B, K].")

    per_branch = (model_prediction.float() - target_velocity.float()).square().flatten(start_dim=2).mean(dim=-1)
    trainable = (strengths < 1.0).to(dtype=per_branch.dtype)
    flow_loss = (per_branch * trainable).sum() / trainable.sum().clamp_min(1.0)
    predicted_x0 = noisy_tokens.float() - sigmas.float().unsqueeze(-1).unsqueeze(-1) * model_prediction.float()

    support = edit_activation.amax(dim=1).float()
    preserve_mask = (1.0 - support).unsqueeze(1).unsqueeze(-1)
    preserve_error = (predicted_x0 - source_tokens.float().unsqueeze(1)).square() * preserve_mask
    preserve_denominator = preserve_mask.expand_as(preserve_error).sum().clamp_min(1.0)
    preserve_loss = preserve_error.sum() / preserve_denominator

    predicted_delta = predicted_x0[:, 1:-1] - predicted_x0[:, :-2]
    target_delta = target_tokens.float()[:, 1:-1] - target_tokens.float()[:, :-2]
    pair_edit_mask = torch.maximum(edit_activation[:, 1:-1], edit_activation[:, :-2]).float().unsqueeze(-1)
    adjacent_error = (predicted_delta - target_delta).square() * pair_edit_mask
    adjacent_denominator = pair_edit_mask.expand_as(adjacent_error).sum().clamp_min(1.0)
    adjacent_loss = adjacent_error.sum() / adjacent_denominator

    loss = flow_loss + preserve_weight * preserve_loss + adjacent_weight * adjacent_loss
    return TrajectoryV3LossOutput(
        loss=loss,
        flow_loss=flow_loss.detach(),
        preserve_loss=preserve_loss.detach(),
        adjacent_loss=adjacent_loss.detach(),
        endpoint_loss=per_branch[:, -1].mean().detach(),
        flow_mse_per_strength=per_branch.detach(),
    )
