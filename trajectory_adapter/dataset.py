from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional

from .config import DEFAULT_STRENGTHS


class TrajectoryStripDataset(Dataset):
    def __init__(
        self,
        dataset_root: str | Path,
        image_size: int = 512,
        sample_indices: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        metadata_path = self.dataset_root / "sample_data_w_scores_500.json"
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.metadata = metadata
        self.sample_indices = list(range(len(metadata))) if sample_indices is None else list(sample_indices)
        self.image_size = image_size
        self.strengths = torch.tensor(DEFAULT_STRENGTHS, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.sample_indices)

    @staticmethod
    def split_strip(strip: Image.Image) -> list[Image.Image]:
        width, height = strip.size
        if width != 9 * height:
            raise ValueError(f"Expected a 9-panel horizontal strip, got size {strip.size}.")
        return [strip.crop((index * height, 0, (index + 1) * height, height)) for index in range(9)]

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC).convert("RGB")
        tensor = functional.pil_to_tensor(image).float().div(255.0)
        return tensor.mul(2.0).sub(1.0)

    def __getitem__(self, index: int) -> dict:
        metadata_index = self.sample_indices[index]
        record = self.metadata[metadata_index]
        image_stem = Path(record["image_name"]).stem
        strip_path = self.dataset_root / "sample_images" / f"{image_stem}_nsamples_7.png"
        with Image.open(strip_path) as strip:
            panels = self.split_strip(strip.convert("RGB"))
        trajectory_frames = panels[1:-1]
        if len(trajectory_frames) != 7:
            raise RuntimeError("The middle section of a valid strip must contain seven frames.")
        target_pixel_values = torch.stack([self._to_tensor(frame) for frame in trajectory_frames])
        return {
            "source_pixel_values": target_pixel_values[0].clone(),
            "target_pixel_values": target_pixel_values,
            "prompt": record["edit_instruction"].replace("_", " "),
            "strengths": self.strengths.clone(),
            "metadata_index": metadata_index,
            "image_name": record["image_name"],
            "category": record["category"],
        }


def collate_trajectory_batch(examples: list[dict]) -> dict:
    return {
        "source_pixel_values": torch.stack([example["source_pixel_values"] for example in examples]),
        "target_pixel_values": torch.stack([example["target_pixel_values"] for example in examples]),
        "strengths": torch.stack([example["strengths"] for example in examples]),
        "prompts": [example["prompt"] for example in examples],
        "metadata_indices": [example["metadata_index"] for example in examples],
    }
