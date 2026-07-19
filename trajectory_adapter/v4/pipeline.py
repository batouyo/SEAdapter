from __future__ import annotations

from pathlib import Path

import torch

from .adapter import FluxKontextTrajectoryAdapterV4
from .config import TrajectoryAdapterV4Config
from .modular_blocks import FluxKontextTrajectoryV4AutoBlocks
from ..config import DEFAULT_STRENGTHS
from ..v3.pipeline_output import FluxKontextTrajectoryV3Output


class FluxKontextTrajectoryV4Pipeline:
    def __init__(self, modular_pipeline, adapter: FluxKontextTrajectoryAdapterV4) -> None:
        self.modular_pipeline = modular_pipeline
        self.adapter = adapter

    @classmethod
    def from_pretrained(cls, model_path: str | Path, adapter_path: str | Path | None = None, torch_dtype=torch.bfloat16, device="cuda"):
        blocks = FluxKontextTrajectoryV4AutoBlocks()
        modular_pipeline = blocks.init_pipeline(str(model_path))
        modular_pipeline.load_components(torch_dtype=torch_dtype)
        modular_pipeline.to(device)
        adapter = (
            FluxKontextTrajectoryAdapterV4(modular_pipeline.transformer, TrajectoryAdapterV4Config(hidden_size=int(modular_pipeline.transformer.inner_dim)))
            if adapter_path is None else FluxKontextTrajectoryAdapterV4.from_pretrained(modular_pipeline.transformer, adapter_path)
        )
        adapter.to(device=device, dtype=torch_dtype).attach().eval()
        return cls(modular_pipeline, adapter)

    @torch.no_grad()
    def __call__(self, image, prompt, strengths=DEFAULT_STRENGTHS, generator: torch.Generator | None = None, **kwargs):
        state = self.modular_pipeline(image=image, prompt=prompt, strengths=strengths, generator=generator, num_images_per_prompt=1, **kwargs)
        values = state.get("strengths")
        return FluxKontextTrajectoryV3Output(
            images=state.get("images"), strengths=tuple(float(value) for value in values[0].tolist()),
            edit_activation=state.get("edit_activation"), edit_support=state.get("edit_support"),
        )
