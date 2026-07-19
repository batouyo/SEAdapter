from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TrajectoryV4LossOutput:
    loss: torch.Tensor
    flow_loss: torch.Tensor
    preserve_loss: torch.Tensor
    trajectory_loss: torch.Tensor
    final_x0: torch.Tensor


def trajectory_v4_cross_rollout_loss(
    first_prediction: torch.Tensor,
    second_prediction: torch.Tensor,
    first_noisy: torch.Tensor,
    second_noisy: torch.Tensor,
    target_velocity: torch.Tensor,
    target_tokens: torch.Tensor,
    source_tokens: torch.Tensor,
    edit_activation: torch.Tensor,
    sigma_high: torch.Tensor,
    sigma_low: torch.Tensor,
    trajectory_weight: float = 0.25,
    preserve_weight: float = 0.10,
) -> TrajectoryV4LossOutput:
    """Two-step, on-policy Cross loss; endpoints are intentionally excluded from direct flow loss."""
    expected = target_tokens.shape
    if any(tensor.shape != expected for tensor in (first_prediction, second_prediction, first_noisy, second_noisy, target_velocity)):
        raise ValueError("All rollout tensors must share [B, K, N, C].")
    batch_size, trajectory_length, _, _ = expected
    if trajectory_length != 7 or source_tokens.shape != (batch_size, *expected[2:]):
        raise ValueError("V4 loss requires seven strengths and matching source tokens.")
    if edit_activation.shape != expected[:3] or sigma_high.shape != (batch_size,) or sigma_low.shape != (batch_size,):
        raise ValueError("V4 loss received invalid masks or sigma shapes.")

    interior = slice(1, -1)
    first_error = (first_prediction[:, interior].float() - target_velocity[:, interior].float()).square().flatten(2).mean(-1)
    second_error = (second_prediction[:, interior].float() - target_velocity[:, interior].float()).square().flatten(2).mean(-1)
    flow_loss = 0.5 * (first_error.mean() + second_error.mean())

    final_x0 = second_noisy.float() - sigma_low[:, None, None, None].float() * second_prediction.float()
    predicted_delta = final_x0[:, 1:] - final_x0[:, :-1]
    target_delta = target_tokens.float()[:, 1:] - target_tokens.float()[:, :-1]
    pair_edit_mask = torch.maximum(edit_activation[:, 1:], edit_activation[:, :-1]).float().unsqueeze(-1)
    trajectory_error = (predicted_delta - target_delta).square() * pair_edit_mask
    trajectory_loss = trajectory_error.sum() / pair_edit_mask.expand_as(trajectory_error).sum().clamp_min(1.0)

    support = edit_activation.amax(dim=1).float()
    preserve_mask = (1.0 - support).unsqueeze(1).unsqueeze(-1)
    preserve_error = (final_x0[:, interior] - source_tokens.float().unsqueeze(1)).square() * preserve_mask
    preserve_loss = preserve_error.sum() / preserve_mask.expand_as(preserve_error).sum().clamp_min(1.0)

    loss = flow_loss + float(trajectory_weight) * trajectory_loss + float(preserve_weight) * preserve_loss
    return TrajectoryV4LossOutput(loss, flow_loss.detach(), preserve_loss.detach(), trajectory_loss.detach(), final_x0.detach())
