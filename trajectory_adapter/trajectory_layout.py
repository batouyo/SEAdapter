from __future__ import annotations

import torch


def validate_trajectory_strengths(strengths: torch.Tensor, trajectory_length: int = 7) -> None:
    if strengths.ndim != 2:
        raise ValueError(f"strengths must have shape [B, K], got {tuple(strengths.shape)}.")
    if strengths.shape[1] != trajectory_length:
        raise ValueError(f"Expected K={trajectory_length}, got K={strengths.shape[1]}.")
    if not torch.all(strengths[:, 1:] > strengths[:, :-1]):
        raise ValueError("Strengths must be strictly increasing within every trajectory.")
    if not torch.all(strengths[:, 0] == 0) or not torch.all(strengths[:, -1] == 1):
        raise ValueError("Every trajectory must start at 0 and end at 1.")


def prepare_strengths(
    strengths: torch.Tensor | list[float] | tuple[float, ...],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    strengths = torch.as_tensor(strengths, device=device, dtype=dtype)
    if strengths.ndim == 1:
        strengths = strengths.unsqueeze(0).expand(batch_size, -1).contiguous()
    elif strengths.shape[0] != batch_size:
        raise ValueError(f"Strength batch {strengths.shape[0]} does not match batch_size={batch_size}.")
    validate_trajectory_strengths(strengths)
    return strengths


def repeat_over_trajectory(tensor: torch.Tensor, trajectory_length: int = 7) -> torch.Tensor:
    if tensor.ndim == 0:
        raise ValueError("Cannot repeat a scalar over a trajectory.")
    expanded_shape = (tensor.shape[0], trajectory_length, *tensor.shape[1:])
    return tensor.unsqueeze(1).expand(expanded_shape).reshape(-1, *tensor.shape[1:]).contiguous()


def flatten_trajectory(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim < 2:
        raise ValueError("A trajectory tensor must have at least [B, K] dimensions.")
    return tensor.reshape(tensor.shape[0] * tensor.shape[1], *tensor.shape[2:]).contiguous()


def unflatten_trajectory(tensor: torch.Tensor, trajectory_length: int = 7) -> torch.Tensor:
    if tensor.shape[0] % trajectory_length != 0:
        raise ValueError(
            f"Flattened batch {tensor.shape[0]} is not divisible by trajectory length {trajectory_length}."
        )
    batch_size = tensor.shape[0] // trajectory_length
    return tensor.reshape(batch_size, trajectory_length, *tensor.shape[1:]).contiguous()
