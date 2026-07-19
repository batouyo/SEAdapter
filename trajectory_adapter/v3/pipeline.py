from __future__ import annotations

from pathlib import Path

import torch

from .adapter import FluxKontextTrajectoryAdapterV3
from .config import DEFAULT_STRENGTHS, TrajectoryAdapterV3Config
from .modular_blocks import FluxKontextTrajectoryV3AutoBlocks
from .pipeline_output import FluxKontextTrajectoryV3Output


class FluxKontextTrajectoryV3Pipeline:
    def __init__(self, modular_pipeline, adapter: FluxKontextTrajectoryAdapterV3) -> None:
        self.modular_pipeline = modular_pipeline
        self.adapter = adapter

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
    ) -> "FluxKontextTrajectoryV3Pipeline":
        blocks = FluxKontextTrajectoryV3AutoBlocks()
        modular_pipeline = blocks.init_pipeline(str(model_path))
        modular_pipeline.load_components(torch_dtype=torch_dtype)
        modular_pipeline.to(device)
        if adapter_path is None:
            adapter = FluxKontextTrajectoryAdapterV3(
                modular_pipeline.transformer,
                TrajectoryAdapterV3Config(hidden_size=int(modular_pipeline.transformer.inner_dim)),
            )
        else:
            adapter = FluxKontextTrajectoryAdapterV3.from_pretrained(modular_pipeline.transformer, adapter_path)
        adapter.to(device=device, dtype=torch_dtype)
        adapter.attach().eval()
        return cls(modular_pipeline=modular_pipeline, adapter=adapter)

    @torch.no_grad()
    def __call__(
        self,
        image,
        prompt: str | list[str],
        strengths: list[float] | tuple[float, ...] = DEFAULT_STRENGTHS,
        generator: torch.Generator | None = None,
        **kwargs,
    ) -> FluxKontextTrajectoryV3Output:
        state = self.modular_pipeline(
            image=image,
            prompt=prompt,
            strengths=strengths,
            generator=generator,
            num_images_per_prompt=1,
            **kwargs,
        )
        strength_tensor = state.get("strengths")
        return FluxKontextTrajectoryV3Output(
            images=state.get("images"),
            strengths=tuple(float(value) for value in strength_tensor[0].tolist()),
            edit_activation=state.get("edit_activation"),
            edit_support=state.get("edit_support"),
        )
