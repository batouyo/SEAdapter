from __future__ import annotations

import numpy as np
import torch
from diffusers.pipelines.flux.pipeline_flux_kontext import calculate_shift, retrieve_timesteps


def build_late_sigma_pairs(
    scheduler,
    num_inference_steps: int,
    cross_start_sigma: float,
    device: torch.device,
    image_seq_len: int,
):
    """Build the same dynamic-shift schedule used by native Flux-Kontext inference."""
    if image_seq_len <= 0:
        raise ValueError("image_seq_len must be positive.")
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    inference_sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    retrieve_timesteps(
        scheduler,
        num_inference_steps=num_inference_steps,
        device=device,
        sigmas=inference_sigmas,
        mu=mu,
    )
    sigmas = scheduler.sigmas.to(device=device, dtype=torch.float32)
    timesteps = scheduler.timesteps.to(device=device)
    valid = [index for index in range(len(timesteps) - 1) if sigmas[index] < cross_start_sigma and sigmas[index + 1] < cross_start_sigma]
    if not valid:
        raise ValueError("The inference schedule has no consecutive late-sigma pair.")
    return sigmas, timesteps, torch.tensor(valid, device=device, dtype=torch.long)


def flow_euler_step(latents: torch.Tensor, velocity: torch.Tensor, sigma_current: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
    shape = (-1,) + (1,) * (latents.ndim - 1)
    return latents + (sigma_next - sigma_current).to(dtype=latents.dtype).view(shape) * velocity
