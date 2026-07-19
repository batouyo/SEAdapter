from __future__ import annotations

from dataclasses import dataclass

import torch

from diffusers.pipelines.flux.pipeline_flux_kontext import calculate_shift


@dataclass(frozen=True)
class TrainingSigmaSchedule:
    """A training-time sigma grid and the time values presented to Flux."""

    sigmas: torch.Tensor
    timesteps: torch.Tensor
    dynamic_shift_mu: float | None


def build_training_sigma_schedule(
    scheduler,
    mode: str,
    image_sequence_length: int,
    device: torch.device,
) -> TrainingSigmaSchedule:
    """Build either the legacy training grid or Flux's native dynamic-shift grid.

    The native mode deliberately retains all 1,000 training points.  It changes
    the distribution of sampled noise levels only; it must not be confused
    with using a short inference schedule during training.
    """
    if mode == "none":
        timesteps = scheduler.timesteps.to(device=device)
        sigmas = scheduler.sigmas[: len(timesteps)].to(device=device)
        return TrainingSigmaSchedule(sigmas=sigmas, timesteps=timesteps, dynamic_shift_mu=None)
    if mode != "native":
        raise ValueError(f"Unsupported training time-shift mode: {mode!r}.")

    config = scheduler.config
    mu = calculate_shift(
        image_sequence_length,
        config.get("base_image_seq_len", 256),
        config.get("max_image_seq_len", 4096),
        config.get("base_shift", 0.5),
        config.get("max_shift", 1.15),
    )
    point_count = int(config.num_train_timesteps)
    base_sigmas = torch.linspace(1.0, 1.0 / point_count, point_count, device=device, dtype=torch.float32)
    sigmas = scheduler.time_shift(mu, 1.0, base_sigmas)
    return TrainingSigmaSchedule(sigmas=sigmas, timesteps=sigmas * point_count, dynamic_shift_mu=mu)
