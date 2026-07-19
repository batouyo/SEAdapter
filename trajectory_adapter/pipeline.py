from __future__ import annotations

from pathlib import Path

import torch

from .adapter import FluxKontextTrajectoryAdapter
from .config import DEFAULT_STRENGTHS, TrajectoryAdapterConfig
from .modular_blocks import FluxKontextTrajectoryAutoBlocks
from .pipeline_output import FluxKontextTrajectoryOutput


class FluxKontextTrajectoryPipeline:
    def __init__(self, modular_pipeline, adapter: FluxKontextTrajectoryAdapter) -> None:
        self.modular_pipeline = modular_pipeline
        self.adapter = adapter

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
    ) -> "FluxKontextTrajectoryPipeline":
        blocks = FluxKontextTrajectoryAutoBlocks()
        modular_pipeline = blocks.init_pipeline(str(model_path))
        modular_pipeline.load_components(torch_dtype=torch_dtype)
        modular_pipeline.to(device)
        if adapter_path is None:
            config = TrajectoryAdapterConfig(hidden_size=int(modular_pipeline.transformer.inner_dim))
            adapter = FluxKontextTrajectoryAdapter(modular_pipeline.transformer, config)
        else:
            adapter = FluxKontextTrajectoryAdapter.from_pretrained(
                modular_pipeline.transformer, adapter_path
            )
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
    ) -> FluxKontextTrajectoryOutput:
        state = self.modular_pipeline(
            image=image,
            prompt=prompt,
            strengths=strengths,
            generator=generator,
            num_images_per_prompt=1,
            **kwargs,
        )
        images = state.get("images")
        strength_tensor = state.get("strengths")
        edit_mask = state.get("edit_mask")
        return FluxKontextTrajectoryOutput(
            images=images,
            strengths=tuple(float(value) for value in strength_tensor[0].tolist()),
            edit_mask=edit_mask,
        )
