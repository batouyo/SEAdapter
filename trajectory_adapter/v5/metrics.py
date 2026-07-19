from __future__ import annotations

import torch
import torch.nn.functional as functional


def progress_from_features(values: torch.Tensor) -> torch.Tensor:
    """Image/latent progress projected on each sample's weak-to-full direction."""

    if values.ndim < 3 or values.shape[1] < 2:
        raise ValueError("Expected [B, K>=2, ...] features.")
    flat = values.float().flatten(start_dim=2)
    weak = flat[:, :1]
    direction = flat[:, -1:] - weak
    return ((flat - weak) * direction).sum(dim=-1) / direction.square().sum(dim=-1).clamp_min(1e-8)


def trajectory_diagnostics_v5(
    predicted: torch.Tensor,
    source: torch.Tensor,
    strengths: torch.Tensor,
    target: torch.Tensor | None = None,
    lpips_metric=None,
) -> dict[str, object]:
    """Report progress, ordering, speed, structure, and optional target error."""

    if predicted.ndim != 5 or source.shape != predicted[:, 0].shape or strengths.shape != predicted.shape[:2]:
        raise ValueError("Expected predicted [B,K,C,H,W], source [B,C,H,W], strengths [B,K].")
    progress = progress_from_features(predicted)
    delta_strength = (strengths[:, 1:] - strengths[:, :-1]).float().clamp_min(1e-6)
    velocities = (progress[:, 1:] - progress[:, :-1]) / delta_strength
    blurred_predicted = functional.avg_pool2d(
        predicted.flatten(0, 1).float(), kernel_size=5, stride=1, padding=2, count_include_pad=False
    ).reshape_as(predicted)
    blurred_source = functional.avg_pool2d(source.float(), kernel_size=5, stride=1, padding=2, count_include_pad=False)
    structure_distance = (blurred_predicted - blurred_source[:, None]).square().flatten(start_dim=2).mean(dim=-1)
    result: dict[str, object] = {
        "progress": progress.mean(dim=0).cpu().tolist(),
        "monotonic_violations": int((progress[:, 1:] < progress[:, :-1]).sum().item()),
        "velocity": velocities.mean(dim=0).cpu().tolist(),
        "velocity_variance": velocities.var(dim=1, unbiased=False).mean().item(),
        "structure_distance_per_strength": structure_distance.mean(dim=0).cpu().tolist(),
    }
    if target is not None:
        if target.shape != predicted.shape:
            raise ValueError("target must match predicted [B,K,C,H,W].")
        result["image_mse_per_strength"] = (
            (predicted.float() - target.float()).square().flatten(start_dim=2).mean(dim=-1).mean(dim=0).cpu().tolist()
        )
        if lpips_metric is not None:
            batch, count = predicted.shape[:2]
            result["image_lpips_per_strength"] = lpips_metric(
                predicted.flatten(0, 1), target.flatten(0, 1)
            ).reshape(batch, count).mean(dim=0).cpu().tolist()
    return result
