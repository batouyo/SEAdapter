from __future__ import annotations

from dataclasses import asdict, dataclass

from ..config import DEFAULT_STRENGTHS


@dataclass(frozen=True)
class TrajectoryAdapterV5Config:
    """Configuration for the independent V5 strength-suppression adapter.

    V5 deliberately has no cross-strength state.  ``strengths`` is only the
    default inference grid; every module also accepts arbitrary values in
    ``[0, 1]`` and arbitrary batch/trajectory lengths.
    """

    architecture_version: int = 5
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS
    hidden_size: int = 3072
    pooled_projection_dim: int = 768
    adapter_dim: int = 256
    monotonic_knot_count: int = 8
    strength_dual_block_indices: tuple[int, ...] = (4, 9, 14, 18)
    modulation_limit: float = 1.0
    conditioning_scheme: str = "fixed_direction_monotonic_suppression_v1"
    base_model_path: str = "/data15/hyp/weight/FLUX.1-Kontext-dev"
    diffusers_revision: str = "cff933cc6d1529e79886598faccf42fce916150d"

    # The terms below are intentionally separate: progress describes whether
    # the requested edit advances with strength, while structure describes
    # non-edit layout drift.  Neither term uses a spatial edit mask.
    progress_weight: float = 0.25
    monotonic_weight: float = 0.10
    uniform_weight: float = 0.10
    structure_weight: float = 0.05
    monotonic_margin: float = 0.01

    def __post_init__(self) -> None:
        if self.architecture_version != 5:
            raise ValueError("V5 checkpoints require architecture_version=5.")
        if self.hidden_size <= 0 or self.pooled_projection_dim <= 0 or self.adapter_dim <= 0:
            raise ValueError("V5 dimensions must be positive.")
        if self.conditioning_scheme != "fixed_direction_monotonic_suppression_v1":
            raise ValueError("V5 requires fixed_direction_monotonic_suppression_v1 conditioning.")
        if self.monotonic_knot_count < 2:
            raise ValueError("monotonic_knot_count must be at least two.")
        if not self.strength_dual_block_indices:
            raise ValueError("V5 requires at least one dual-block injection.")
        if len(set(self.strength_dual_block_indices)) != len(self.strength_dual_block_indices):
            raise ValueError("strength_dual_block_indices must be unique.")
        if any(not 0.0 <= value <= 1.0 for value in self.strengths):
            raise ValueError("Default strengths must lie in [0, 1].")
        if self.modulation_limit <= 0:
            raise ValueError("modulation_limit must be positive.")
        if min(self.progress_weight, self.monotonic_weight, self.uniform_weight, self.structure_weight) < 0:
            raise ValueError("Loss weights cannot be negative.")
        if self.monotonic_margin < 0:
            raise ValueError("monotonic_margin cannot be negative.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "TrajectoryAdapterV5Config":
        values = dict(values)
        if values.get("conditioning_scheme") != "fixed_direction_monotonic_suppression_v1":
            raise ValueError(
                "This checkpoint predates fixed-direction V5 conditioning and is intentionally incompatible."
            )
        if values.get("architecture_version") != 5:
            raise ValueError("Only V5 checkpoints can be loaded as V5.")
        for name in ("strengths", "strength_dual_block_indices"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)
