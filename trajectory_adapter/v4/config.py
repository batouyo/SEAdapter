from __future__ import annotations

from dataclasses import asdict, dataclass

from ..config import DEFAULT_STRENGTHS


@dataclass(frozen=True)
class TrajectoryAdapterV4Config:
    """Configuration for the endpoint-anchored V4 trajectory adapter."""

    architecture_version: int = 4
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS
    hidden_size: int = 3072
    adapter_dim: int = 256
    num_fourier_frequencies: int = 16
    strength_dual_block_indices: tuple[int, ...] = (4, 9, 14, 18)
    cross_dual_block_indices: tuple[int, ...] = (9, 14, 18)
    enable_strength_modulation: bool = True
    enable_cross_strength: bool = True
    modulation_limit: float = 1.0
    cross_start_sigma: float = 0.5
    cross_time_exponent: float = 2.0
    cross_max_native_ratio: float = 0.1
    gate_threshold: float = 0.2
    gate_temperature: float = 0.05
    gate_initial_steps: int = 4
    gate_smoothing_kernel: int = 3
    gate_ema_decay: float = 0.5
    base_model_path: str = "/data15/hyp/weight/FLUX.1-Kontext-dev"
    diffusers_revision: str = "cff933cc6d1529e79886598faccf42fce916150d"

    def __post_init__(self) -> None:
        if self.architecture_version != 4:
            raise ValueError("V4 checkpoints require architecture_version=4.")
        if len(self.strengths) != 7:
            raise ValueError("V4 requires exactly seven strengths.")
        if self.strengths[0] != 0.0 or self.strengths[-1] != 1.0:
            raise ValueError("V4 requires exact 0.0 and 1.0 endpoints.")
        if any(right <= left for left, right in zip(self.strengths, self.strengths[1:])):
            raise ValueError("V4 strengths must be strictly increasing.")
        if not self.strength_dual_block_indices:
            raise ValueError("V4 requires at least one strength dual block.")
        if not set(self.cross_dual_block_indices).issubset(self.strength_dual_block_indices):
            raise ValueError("Cross dual blocks must be a subset of strength dual blocks.")
        if self.adapter_dim <= 0 or self.num_fourier_frequencies <= 0:
            raise ValueError("Adapter dimensions must be positive.")
        if self.modulation_limit <= 0:
            raise ValueError("modulation_limit must be positive.")
        if not 0.0 < self.cross_start_sigma <= 1.0:
            raise ValueError("cross_start_sigma must lie in (0, 1].")
        if self.cross_time_exponent <= 0:
            raise ValueError("cross_time_exponent must be positive.")
        if not 0.0 < self.cross_max_native_ratio <= 1.0:
            raise ValueError("cross_max_native_ratio must lie in (0, 1].")
        if self.gate_temperature <= 0:
            raise ValueError("gate_temperature must be positive.")
        if self.gate_smoothing_kernel < 1 or self.gate_smoothing_kernel % 2 == 0:
            raise ValueError("gate_smoothing_kernel must be a positive odd integer.")
        if not 0.0 <= self.gate_ema_decay < 1.0:
            raise ValueError("gate_ema_decay must be in [0, 1).")

    @property
    def trajectory_length(self) -> int:
        return len(self.strengths)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "TrajectoryAdapterV4Config":
        values = dict(values)
        if values.get("architecture_version") != 4:
            raise ValueError("V4 checkpoints require architecture_version=4.")
        for name in ("strengths", "strength_dual_block_indices", "cross_dual_block_indices"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)
