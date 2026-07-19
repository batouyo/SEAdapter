from __future__ import annotations

import torch
import torch.nn.functional as functional


def progress_from_features(
    values: torch.Tensor,
    weak_reference: torch.Tensor,
    full_reference: torch.Tensor,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-reference latent/image progress proxy, not semantic edit strength."""

    if values.ndim < 3:
        raise ValueError("Expected values shaped [B, K, ...].")
    if weak_reference.shape != values.shape[:1] + values.shape[2:]:
        raise ValueError("weak_reference must match one frame of values.")
    if full_reference.shape != weak_reference.shape:
        raise ValueError("full_reference must match weak_reference.")
    weak = weak_reference.float().unsqueeze(1)
    direction = full_reference.float().unsqueeze(1) - weak
    numerator = ((values.float() - weak) * direction).flatten(start_dim=2).sum(dim=-1)
    denominator = direction.square().flatten(start_dim=2).sum(dim=-1)
    valid = denominator[:, 0] > float(epsilon)
    progress = numerator / denominator.clamp_min(float(epsilon))
    return torch.where(valid[:, None], progress, torch.zeros_like(progress)), valid


def trajectory_diagnostics_v5(
    predicted: torch.Tensor,
    strengths: torch.Tensor,
    progress_weak_reference: torch.Tensor,
    progress_full_reference: torch.Tensor,
    target: torch.Tensor | None = None,
    lpips_metric=None,
) -> dict[str, object]:
    """Report fixed-reference trajectory proxies and separate structure metrics."""

    if predicted.ndim != 5 or strengths.shape != predicted.shape[:2]:
        raise ValueError("Expected predicted [B,K,C,H,W] and strengths [B,K].")
    if strengths.shape[1] < 2 or not torch.all(strengths[:, 1:] > strengths[:, :-1]):
        raise ValueError("Trajectory diagnostics require strictly increasing strengths with K >= 2.")
    progress, progress_valid = progress_from_features(
        predicted, progress_weak_reference, progress_full_reference
    )
    delta_strength = strengths[:, 1:] - strengths[:, :-1]
    delta_progress = progress[:, 1:] - progress[:, :-1]
    velocities = delta_progress / delta_strength
    if bool(progress_valid.any()):
        valid_velocities = velocities[progress_valid]
        velocity_variance = valid_velocities.var(dim=1, unbiased=False).mean().item()
    else:
        velocity_variance = 0.0

    blurred_predicted = functional.avg_pool2d(
        predicted.flatten(0, 1).float(), kernel_size=5, stride=1, padding=2, count_include_pad=False
    ).reshape_as(predicted)
    blurred_source = functional.avg_pool2d(
        progress_weak_reference.float(), kernel_size=5, stride=1, padding=2, count_include_pad=False
    )
    source_drift = (blurred_predicted - blurred_source[:, None]).square().flatten(start_dim=2).mean(dim=-1)
    result: dict[str, object] = {
        "progress_proxy": progress.mean(dim=0).cpu().tolist(),
        "progress_reference_valid_samples": int(progress_valid.sum().item()),
        "monotonic_violations": int(((delta_progress < 0) & progress_valid[:, None]).sum().item()),
        "velocity_proxy": velocities.mean(dim=0).cpu().tolist(),
        "velocity_proxy_variance": velocity_variance,
        "structure_source_drift_per_strength": source_drift.mean(dim=0).cpu().tolist(),
    }
    if target is not None:
        if target.shape != predicted.shape:
            raise ValueError("target must match predicted [B,K,C,H,W].")
        blurred_target = functional.avg_pool2d(
            target.flatten(0, 1).float(), kernel_size=5, stride=1, padding=2, count_include_pad=False
        ).reshape_as(target)
        result["structure_target_error_per_strength"] = (
            (blurred_predicted - blurred_target).square().flatten(start_dim=2).mean(dim=-1).mean(dim=0).cpu().tolist()
        )
        result["image_mse_per_strength"] = (
            (predicted.float() - target.float()).square().flatten(start_dim=2).mean(dim=-1).mean(dim=0).cpu().tolist()
        )
        if lpips_metric is not None:
            batch, count = predicted.shape[:2]
            result["image_lpips_per_strength"] = lpips_metric(
                predicted.flatten(0, 1), target.flatten(0, 1)
            ).reshape(batch, count).mean(dim=0).cpu().tolist()
    return result
