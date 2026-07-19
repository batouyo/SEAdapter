from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch

from diffusers.utils import BaseOutput

from ..config import DEFAULT_STRENGTHS
from .adapter import FluxKontextStrengthSuppressionAdapterV5
from .config import TrajectoryAdapterV5Config
from .modular_blocks import FluxKontextTrajectoryV5AutoBlocks
from .runtime import assert_diffusers_revision


@dataclass
class FluxKontextTrajectoryV5Output(BaseOutput):
    images: list[list]
    strengths: tuple[float, ...] | tuple[tuple[float, ...], ...]


class FluxKontextTrajectoryV5Pipeline:
    """Flux-Kontext wrapper whose branches are independent strength calls."""

    def __init__(self, modular_pipeline, adapter: FluxKontextStrengthSuppressionAdapterV5) -> None:
        self.modular_pipeline = modular_pipeline
        self.adapter = adapter

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        torch_dtype=torch.bfloat16,
        device="cuda",
    ):
        expected = (
            TrajectoryAdapterV5Config.from_dict(
                json.loads((Path(adapter_path) / "adapter_config.json").read_text(encoding="utf-8"))
            ).diffusers_revision
            if adapter_path is not None
            else TrajectoryAdapterV5Config().diffusers_revision
        )
        assert_diffusers_revision(expected)
        blocks = FluxKontextTrajectoryV5AutoBlocks()
        modular_pipeline = blocks.init_pipeline(str(model_path))
        modular_pipeline.load_components(torch_dtype=torch_dtype)
        modular_pipeline.to(device)
        adapter = (
            FluxKontextStrengthSuppressionAdapterV5(modular_pipeline.transformer)
            if adapter_path is None
            else FluxKontextStrengthSuppressionAdapterV5.from_pretrained(
                modular_pipeline.transformer, adapter_path
            )
        )
        adapter.to(device=device, dtype=torch_dtype).attach().eval()
        return cls(modular_pipeline, adapter)

    @torch.no_grad()
    def __call__(self, image, prompt, strengths=DEFAULT_STRENGTHS, generator: torch.Generator | None = None, **kwargs):
        state = self.modular_pipeline(
            image=image,
            prompt=prompt,
            strengths=strengths,
            generator=generator,
            num_images_per_prompt=1,
            **kwargs,
        )
        values = state.get("strengths").detach().float().cpu()
        if values.shape[0] == 1:
            output_strengths: tuple[float, ...] | tuple[tuple[float, ...], ...] = tuple(
                float(value) for value in values[0].tolist()
            )
        else:
            output_strengths = tuple(tuple(float(value) for value in row.tolist()) for row in values)
        return FluxKontextTrajectoryV5Output(images=state.get("images"), strengths=output_strengths)
