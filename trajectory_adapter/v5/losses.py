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
    """Default progress feature: the predicted clean packed latent itself."""

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        return values.float()


class LowFrequencyLatentStructure:
    """Default structure feature: token-level latent layout after a small blur.

    It has no trainable parameters.  If the packed grid geometry is unavailable
    it falls back to token features, so non-square inputs remain supported.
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
    velocities: torch.Tensor
    monotonic_violations: torch.Tensor
    predicted_x0: torch.Tensor


class TrajectoryLossV5:
    """Losses for a trajectory of independent, batch-vectorized predictions."""

    def __init__(
        self,
        progress_weight: float = 0.25,
        monotonic_weight: float = 0.10,
        uniform_weight: float = 0.10,
        structure_weight: float = 0.05,
        monotonic_margin: float = 0.01,
        feature_extractor: TrajectoryFeatureExtractorV5 | None = None,
        structure_extractor: StructureFeatureExtractorV5 | None = None,
    ) -> None:
        self.progress_weight = float(progress_weight)
        self.monotonic_weight = float(monotonic_weight)
        self.uniform_weight = float(uniform_weight)
        self.structure_weight = float(structure_weight)
        self.monotonic_margin = float(monotonic_margin)
        self.feature_extractor = feature_extractor or IdentityLatentFeature()
        self.structure_extractor = structure_extractor or LowFrequencyLatentStructure()

    @staticmethod
    def edit_progress(features: torch.Tensor) -> torch.Tensor:
        """Project each frame onto its own weak-to-native-full edit direction."""

        if features.ndim != 4 or features.shape[1] < 2:
            raise ValueError("Progress requires feature tensors shaped [B, K>=2, N, C].")
        weak = features[:, :1]
        full_delta = features[:, -1:] - weak
        delta = features - weak
        numerator = (delta * full_delta).flatten(start_dim=2).sum(dim=-1)
        denominator = full_delta.square().flatten(start_dim=2).sum(dim=-1).clamp_min(1e-8)
        return numerator / denominator

    @staticmethod
    def _validate(prediction: torch.Tensor, target_velocity: torch.Tensor, noisy: torch.Tensor, target_tokens: torch.Tensor, source_tokens: torch.Tensor, strengths: torch.Tensor) -> None:
        if prediction.shape != target_velocity.shape or prediction.shape != noisy.shape or prediction.shape != target_tokens.shape:
            raise ValueError("prediction, target_velocity, noisy, and target_tokens must share [B, K, N, C].")
        if prediction.ndim != 4 or strengths.shape != prediction.shape[:2]:
            raise ValueError("V5 loss requires strengths [B, K] and trajectory tensors [B, K, N, C].")
        if source_tokens.shape != (prediction.shape[0], *prediction.shape[2:]):
            raise ValueError("source_tokens must have shape [B, N, C].")
        if not torch.all(strengths[:, 1:] >= strengths[:, :-1]):
            raise ValueError("Trajectory losses require strengths in non-decreasing order.")

    def __call__(
        self,
        prediction: torch.Tensor,
        target_velocity: torch.Tensor,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
        target_tokens: torch.Tensor,
        source_tokens: torch.Tensor,
        strengths: torch.Tensor,
        grid_shape: tuple[int, int] | None = None,
    ) -> TrajectoryV5LossOutput:
        self._validate(prediction, target_velocity, noisy, target_tokens, source_tokens, strengths)
        batch, count = strengths.shape
        if sigma.shape not in {(batch,), (batch, count)}:
            raise ValueError("sigma must have shape [B] or [B, K].")
        sigma = sigma.reshape(batch, -1)
        if sigma.shape[1] == 1:
            sigma = sigma.expand(-1, count)
        predicted_x0 = noisy.float() - sigma[:, :, None, None].float() * prediction.float()

        trainable = strengths < (1.0 - 1e-7)
        flow_per_strength = (prediction.float() - target_velocity.float()).square().flatten(start_dim=2).mean(dim=-1)
        flow_loss = (flow_per_strength * trainable).sum() / trainable.sum().clamp_min(1)

        predicted_features = self.feature_extractor(predicted_x0)
        progress = self.edit_progress(predicted_features)
        progress_loss = ((progress - strengths.float()).square() * trainable).sum() / trainable.sum().clamp_min(1)

        if count < 2:
            monotonic_loss = progress.new_zeros(())
            uniform_loss = progress.new_zeros(())
            velocities = progress.new_zeros((batch, 0))
            violations = torch.zeros((batch, 0), device=progress.device, dtype=torch.bool)
        else:
            delta_strength = (strengths[:, 1:] - strengths[:, :-1]).float().clamp_min(1e-6)
            delta_progress = progress[:, 1:] - progress[:, :-1]
            required_progress = self.monotonic_margin * delta_strength
            ranking = functional.relu(required_progress - delta_progress)
            pair_trainable = trainable[:, 1:] | trainable[:, :-1]
            monotonic_loss = (ranking * pair_trainable).sum() / pair_trainable.sum().clamp_min(1)
            velocities = delta_progress / delta_strength
            uniform_loss = (velocities - velocities.mean(dim=1, keepdim=True)).square().mean()
            violations = delta_progress < 0

        source_features = self.structure_extractor(
            source_tokens.float().unsqueeze(1).expand(-1, count, -1, -1), grid_shape
        )
        predicted_structure = self.structure_extractor(predicted_x0, grid_shape)
        target_structure = self.structure_extractor(target_tokens.float(), grid_shape).detach()
        predicted_drift = (predicted_structure - source_features).square().flatten(start_dim=2).mean(dim=-1)
        allowed_drift = (target_structure - source_features).square().flatten(start_dim=2).mean(dim=-1)
        # Every token contributes.  The model may make the documented edit, but
        # it is penalized for structural drift beyond the labelled trajectory.
        structure_loss = (functional.relu(predicted_drift - allowed_drift) * trainable).sum() / trainable.sum().clamp_min(1)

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
            velocities=velocities.detach(),
            monotonic_violations=violations.detach(),
            predicted_x0=predicted_x0.detach(),
        )
