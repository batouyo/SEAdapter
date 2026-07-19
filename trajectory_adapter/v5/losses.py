from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as functional


class TrajectoryFeatureExtractorV5(Protocol):
    """Replaceable frozen feature interface for edit-progress supervision."""

    def __call__(self, values: torch.Tensor) -> torch.Tensor: ...


class StructureFeatureExtractorV5(Protocol):
    """Replaceable frozen feature interface for layout/geometry supervision."""

    def __call__(self, values: torch.Tensor, grid_shape: tuple[int, int] | None = None) -> torch.Tensor: ...


class IdentityLatentFeature:
    """Debugging-only latent proxy; it is not a semantic edit-strength metric."""

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        return values.float()


class LowFrequencyLatentStructure:
    """Non-trainable low-frequency latent structure proxy.

    This is a structural surrogate, not a semantic representation. A later
    frozen DINO/VLM/task-specific extractor can replace it through the existing
    StructureFeatureExtractorV5 interface.
    """

    def __call__(self, values: torch.Tensor, grid_shape: tuple[int, int] | None = None) -> torch.Tensor:
        values = values.float()
        if values.ndim != 4:
            raise ValueError("Structure features expect [B, K, N, C].")
        if grid_shape is None or grid_shape[0] * grid_shape[1] != values.shape[2]:
            return values
        batch, count, tokens, channels = values.shape
        height, width = grid_shape
        image = values.reshape(batch * count, height, width, channels).permute(0, 3, 1, 2)
        blurred = functional.avg_pool2d(image, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        return blurred.permute(0, 2, 3, 1).reshape(batch, count, tokens, channels)


@dataclass
class TrajectoryV5LossOutput:
    loss: torch.Tensor
    flow_loss: torch.Tensor
    progress_loss: torch.Tensor
    monotonic_loss: torch.Tensor
    uniform_loss: torch.Tensor
    structure_loss: torch.Tensor
    progress: torch.Tensor
    progress_valid_mask: torch.Tensor
    velocities: torch.Tensor
    monotonic_violations: torch.Tensor
    structure_source_drift: torch.Tensor
    predicted_x0: torch.Tensor


class TrajectoryLossV5:
    """Losses for independent V5 branches with fixed progress references.

    The default latent progress is only a debugging proxy. It deliberately uses
    explicit, detached source/native references rather than predicted endpoint
    frames, so every checkpoint is evaluated in the same coordinate system.
    """

    def __init__(
        self,
        progress_weight: float = 0.25,
        monotonic_weight: float = 0.10,
        uniform_weight: float = 0.10,
        structure_weight: float = 0.05,
        monotonic_margin: float = 0.01,
        progress_direction_epsilon: float = 1e-8,
        feature_extractor: TrajectoryFeatureExtractorV5 | None = None,
        structure_extractor: StructureFeatureExtractorV5 | None = None,
    ) -> None:
        self.progress_weight = float(progress_weight)
        self.monotonic_weight = float(monotonic_weight)
        self.uniform_weight = float(uniform_weight)
        self.structure_weight = float(structure_weight)
        self.monotonic_margin = float(monotonic_margin)
        self.progress_direction_epsilon = float(progress_direction_epsilon)
        self.feature_extractor = feature_extractor or IdentityLatentFeature()
        self.structure_extractor = structure_extractor or LowFrequencyLatentStructure()

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask.to(dtype=values.dtype)).sum() / mask.sum().clamp_min(1).to(dtype=values.dtype)

    @staticmethod
    def edit_progress(
        features: torch.Tensor,
        weak_reference: torch.Tensor,
        full_reference: torch.Tensor,
        epsilon: float = 1e-8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project frames onto one explicit source-to-native-full direction."""

        if features.ndim != 4:
            raise ValueError("features must have shape [B, K, ...].")
        if weak_reference.shape != features.shape[:1] + features.shape[2:]:
            raise ValueError("progress_weak_reference must have shape [B, ...] matching feature frames.")
        if full_reference.shape != weak_reference.shape:
            raise ValueError("progress_full_reference must match progress_weak_reference.")
        weak = weak_reference.float().unsqueeze(1)
        full_delta = full_reference.float().unsqueeze(1) - weak
        delta = features.float() - weak
        numerator = (delta * full_delta).flatten(start_dim=2).sum(dim=-1)
        denominator = full_delta.square().flatten(start_dim=2).sum(dim=-1)
        valid = denominator[:, 0] > float(epsilon)
        progress = numerator / denominator.clamp_min(float(epsilon))
        return torch.where(valid[:, None], progress, torch.zeros_like(progress)), valid

    @staticmethod
    def _validate(
        prediction: torch.Tensor,
        target_velocity: torch.Tensor,
        noisy: torch.Tensor,
        target_tokens: torch.Tensor,
        source_tokens: torch.Tensor,
        strengths: torch.Tensor,
        progress_weak_reference: torch.Tensor,
        progress_full_reference: torch.Tensor,
    ) -> None:
        if prediction.shape != target_velocity.shape or prediction.shape != noisy.shape or prediction.shape != target_tokens.shape:
            raise ValueError("prediction, target_velocity, noisy, and target_tokens must share [B, K, N, C].")
        if prediction.ndim != 4 or strengths.shape != prediction.shape[:2]:
            raise ValueError("V5 loss requires strengths [B, K] and trajectory tensors [B, K, N, C].")
        if strengths.shape[1] < 2:
            raise ValueError("Trajectory losses require at least two strength values.")
        if not torch.isfinite(strengths).all() or not torch.all((strengths >= 0) & (strengths <= 1)):
            raise ValueError("Strengths must be finite values in [0, 1].")
        if not torch.all(strengths[:, 1:] > strengths[:, :-1]):
            raise ValueError("Trajectory losses require strictly increasing, non-repeated strengths.")
        expected_frame = (prediction.shape[0], *prediction.shape[2:])
        if source_tokens.shape != expected_frame:
            raise ValueError("source_tokens must have shape [B, N, C].")
        if progress_weak_reference.shape != expected_frame or progress_full_reference.shape != expected_frame:
            raise ValueError("Progress references must each have shape [B, N, C].")

    def __call__(
        self,
        prediction: torch.Tensor,
        target_velocity: torch.Tensor,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
        target_tokens: torch.Tensor,
        source_tokens: torch.Tensor,
        strengths: torch.Tensor,
        progress_weak_reference: torch.Tensor,
        progress_full_reference: torch.Tensor,
        grid_shape: tuple[int, int] | None = None,
    ) -> TrajectoryV5LossOutput:
        self._validate(
            prediction, target_velocity, noisy, target_tokens, source_tokens, strengths,
            progress_weak_reference, progress_full_reference,
        )
        batch, count = strengths.shape
        if sigma.shape not in {(batch,), (batch, count)}:
            raise ValueError("sigma must have shape [B] or [B, K].")
        sigma = sigma.reshape(batch, -1)
        if sigma.shape[1] == 1:
            sigma = sigma.expand(-1, count)
        predicted_x0 = noisy.float() - sigma[:, :, None, None].float() * prediction.float()

        # s=1 is a hard native branch and has no trainable adapter path. Keep it
        # out of optimization averages while retaining it as a fixed reference.
        trainable = strengths < (1.0 - 1e-7)
        flow_per_strength = (prediction.float() - target_velocity.float()).square().flatten(start_dim=2).mean(dim=-1)
        flow_loss = self._masked_mean(flow_per_strength, trainable)

        predicted_features = self.feature_extractor(predicted_x0)
        weak_features = self.feature_extractor(progress_weak_reference.float()).detach()
        full_features = self.feature_extractor(progress_full_reference.float()).detach()
        progress, progress_valid_mask = self.edit_progress(
            predicted_features, weak_features, full_features, self.progress_direction_epsilon
        )
        progress_mask = trainable & progress_valid_mask[:, None]
        progress_loss = self._masked_mean((progress - strengths.float()).square(), progress_mask)

        delta_strength = strengths[:, 1:] - strengths[:, :-1]
        delta_progress = progress[:, 1:] - progress[:, :-1]
        required_progress = self.monotonic_margin * delta_strength
        pair_valid = progress_valid_mask[:, None].expand(-1, count - 1)
        monotonic_loss = self._masked_mean(functional.relu(required_progress - delta_progress), pair_valid)
        velocities = delta_progress / delta_strength
        if bool(progress_valid_mask.any()):
            valid_velocities = velocities[progress_valid_mask]
            uniform_loss = (valid_velocities - valid_velocities.mean(dim=1, keepdim=True)).square().mean()
        else:
            uniform_loss = progress.new_zeros(())
        violations = (delta_progress < 0) & pair_valid

        source_structure = self.structure_extractor(
            source_tokens.float().unsqueeze(1).expand(-1, count, -1, -1), grid_shape
        )
        predicted_structure = self.structure_extractor(predicted_x0, grid_shape)
        target_structure = self.structure_extractor(target_tokens.float(), grid_shape).detach()
        structure_target_error = (predicted_structure - target_structure).square().flatten(start_dim=2).mean(dim=-1)
        structure_loss = self._masked_mean(structure_target_error, trainable)
        structure_source_drift = (predicted_structure - source_structure).square().flatten(start_dim=2).mean(dim=-1)

        total = (
            flow_loss
            + self.progress_weight * progress_loss
            + self.monotonic_weight * monotonic_loss
            + self.uniform_weight * uniform_loss
            + self.structure_weight * structure_loss
        )
        return TrajectoryV5LossOutput(
            loss=total,
            flow_loss=flow_loss.detach(),
            progress_loss=progress_loss.detach(),
            monotonic_loss=monotonic_loss.detach(),
            uniform_loss=uniform_loss.detach(),
            structure_loss=structure_loss.detach(),
            progress=progress.detach(),
            progress_valid_mask=progress_valid_mask.detach(),
            velocities=velocities.detach(),
            monotonic_violations=violations.detach(),
            structure_source_drift=structure_source_drift.detach(),
            predicted_x0=predicted_x0.detach(),
        )
