from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

from diffusers.utils import BaseOutput

from ..config import DEFAULT_STRENGTHS
from .adapter import FluxKontextStrengthSuppressionAdapterV5
from .config import TrajectoryAdapterV5Config
from .modular_blocks import FluxKontextTrajectoryV5AutoBlocks
from .pipeline_inputs import prepare_strengths_v5
from .runtime import assert_diffusers_revision


@dataclass
class FluxKontextTrajectoryV5Output(BaseOutput):
    images: list[list]
    strengths: tuple[float, ...] | tuple[tuple[float, ...], ...]


class FluxKontextTrajectoryV5Pipeline:
    """Flux-Kontext wrapper with exactly branch-local strength execution.

    V5 must return the same branch for a standalone strength request and for the
    same strength inside a larger or reordered grid. GPU kernels can legitimately
    change floating-point reduction order when the batch shape changes, so the
    public API runs one strength column per call from an identical generator
    state. This is slower than K-way vectorization, but it is the only way to
    make branch independence an executable guarantee rather than an aspiration.
    """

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

    @staticmethod
    def _batch_size(image: Any) -> int:
        if isinstance(image, (list, tuple)):
            return len(image)
        if isinstance(image, torch.Tensor) and image.ndim == 4:
            return int(image.shape[0])
        return 1

    @staticmethod
    def _clone_generator(generator: torch.Generator) -> torch.Generator:
        clone = torch.Generator(device=generator.device)
        clone.set_state(generator.get_state())
        return clone

    def _shared_generator(self, generator: torch.Generator | None) -> torch.Generator:
        if generator is not None:
            return self._clone_generator(generator)
        device = next(self.adapter.parameters()).device
        return torch.Generator(device=device).manual_seed(torch.seed())

    @staticmethod
    def _single_column_images(images: Any, batch_size: int) -> list:
        if not isinstance(images, list) or len(images) != batch_size:
            raise TypeError("V5 modular pipeline must return a list grouped as [B][1] for one strength column.")
        result = []
        for row in images:
            if not isinstance(row, list) or len(row) != 1:
                raise TypeError("V5 single-strength execution must return exactly one image per sample.")
            result.append(row[0])
        return result

    @torch.no_grad()
    def __call__(self, image, prompt, strengths=DEFAULT_STRENGTHS, generator: torch.Generator | None = None, **kwargs):
        batch_size = self._batch_size(image)
        values = prepare_strengths_v5(strengths, batch_size, next(self.adapter.parameters()).device)
        base_generator = self._shared_generator(generator)
        grouped_images = [[] for _ in range(batch_size)]
        for column in range(values.shape[1]):
            state = self.modular_pipeline(
                image=image,
                prompt=prompt,
                strengths=values[:, column : column + 1],
                generator=self._clone_generator(base_generator),
                num_images_per_prompt=1,
                **kwargs,
            )
            for row, frame in enumerate(self._single_column_images(state.get("images"), batch_size)):
                grouped_images[row].append(frame)
        values_cpu = values.detach().float().cpu()
        if batch_size == 1:
            output_strengths: tuple[float, ...] | tuple[tuple[float, ...], ...] = tuple(
                float(value) for value in values_cpu[0].tolist()
            )
        else:
            output_strengths = tuple(tuple(float(value) for value in row.tolist()) for row in values_cpu)
        return FluxKontextTrajectoryV5Output(images=grouped_images, strengths=output_strengths)
