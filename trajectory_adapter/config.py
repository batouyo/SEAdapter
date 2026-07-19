from __future__ import annotations

from dataclasses import asdict, dataclass


DEFAULT_STRENGTHS = (0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 1.0)


@dataclass(frozen=True)
class TrajectoryAdapterConfig:
    architecture_version: int = 2
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS
    hidden_size: int = 3072
    adapter_dim: int = 256
    num_fourier_frequencies: int = 16
    # Independent strength residuals tell a branch how much to edit.  They are
    # confined to dual blocks because target/source image token boundaries are
    # explicit there.
    strength_dual_block_indices: tuple[int, ...] = (4, 9, 14, 18)
    # Cross-Strength is intentionally narrower: it coordinates an already
    # edited trajectory, rather than becoming another image generator.
    cross_dual_block_indices: tuple[int, ...] = (9, 14, 18)
    enable_cross_strength: bool = True
    cross_lora_rank: int = 16
    cross_alpha_max: float = 0.05
    gate_threshold: float = 0.2
    gate_temperature: float = 0.05
    gate_initial_steps: int = 4
    gate_smoothing_kernel: int = 3
    gate_ema_decay: float = 0.5
    base_model_path: str = "/data15/hyp/weight/FLUX.1-Kontext-dev"
    diffusers_revision: str = "cff933cc6d1529e79886598faccf42fce916150d"

    def __post_init__(self) -> None:
        if len(self.strengths) != 7:
            raise ValueError(f"The first version requires exactly 7 strengths, got {len(self.strengths)}.")
        if self.strengths[0] != 0.0 or self.strengths[-1] != 1.0:
            raise ValueError("Strength endpoints must be exactly 0.0 and 1.0.")
        if any(right <= left for left, right in zip(self.strengths, self.strengths[1:])):
            raise ValueError("Strengths must be strictly increasing.")
        if self.architecture_version != 2:
            raise ValueError("This implementation only supports trajectory adapter architecture version 2.")
        if not self.strength_dual_block_indices:
            raise ValueError("V2 requires at least one strength-injection dual block.")
        if not set(self.cross_dual_block_indices).issubset(self.strength_dual_block_indices):
            raise ValueError("cross_dual_block_indices must be a subset of strength_dual_block_indices.")
        if self.cross_lora_rank <= 0:
            raise ValueError("cross_lora_rank must be positive.")
        if not 0.0 < self.cross_alpha_max <= 1.0:
            raise ValueError("cross_alpha_max must be in (0, 1].")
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
    def from_dict(cls, values: dict) -> "TrajectoryAdapterConfig":
        values = dict(values)
        if values.get("architecture_version", 1) != 2:
            raise ValueError(
                "This is a V1 trajectory-adapter checkpoint. V2 changes the Cross-Strength architecture "
                "and intentionally cannot load V1 weights as if they were equivalent."
            )
        for name in ("strengths", "strength_dual_block_indices", "cross_dual_block_indices"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)
