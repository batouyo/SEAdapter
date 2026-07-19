from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TrajectoryLossOutput:
    loss: torch.Tensor
    flow_loss: torch.Tensor
    delta_loss: torch.Tensor
    endpoint_loss: torch.Tensor
    flow_mse_per_strength: torch.Tensor
    delta_mse_per_pair: torch.Tensor


def trajectory_flow_matching_loss(
    model_prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    strengths: torch.Tensor,
    weighting: torch.Tensor | None = None,
    delta_weight: float = 0.0,
) -> TrajectoryLossOutput:
    if model_prediction.shape != target_velocity.shape:
        raise ValueError("model_prediction and target_velocity must have identical shapes.")
    if model_prediction.ndim < 3 or model_prediction.shape[:2] != strengths.shape:
        raise ValueError("Predictions must start with [B, K] dimensions matching strengths.")
    squared_error = (model_prediction.float() - target_velocity.float()).square()
    if weighting is not None:
        while weighting.ndim < squared_error.ndim:
            weighting = weighting.unsqueeze(-1)
        squared_error = squared_error * weighting.float()
    per_branch = squared_error.flatten(start_dim=2).mean(dim=-1)
    trainable_branches = (strengths < 1.0).to(dtype=per_branch.dtype)
    flow_loss = (per_branch * trainable_branches).sum() / trainable_branches.sum().clamp_min(1.0)

    # The final pair (5/6 -> 1) is intentionally absent. The s=1 branch is
    # frozen to native Flux, so forcing its delta to equal the dataset delta
    # would make the trainable 5/6 branch compensate for a fixed endpoint.
    predicted_delta = model_prediction[:, 1:-1] - model_prediction[:, :-2]
    target_delta = target_velocity[:, 1:-1] - target_velocity[:, :-2]
    delta_mse_per_pair = (
        (predicted_delta.float() - target_delta.float()).square().flatten(start_dim=2).mean(dim=-1)
    )
    delta_loss = delta_mse_per_pair.mean()
    endpoint_loss = per_branch[:, -1].mean()
    loss = flow_loss + delta_weight * delta_loss
    return TrajectoryLossOutput(
        loss=loss,
        flow_loss=flow_loss.detach(),
        delta_loss=delta_loss.detach(),
        endpoint_loss=endpoint_loss.detach(),
        flow_mse_per_strength=per_branch.detach(),
        delta_mse_per_pair=delta_mse_per_pair.detach(),
    )
