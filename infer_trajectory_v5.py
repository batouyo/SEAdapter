from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional

from trajectory_adapter.dataset import TrajectoryStripDataset
from trajectory_adapter.v5.pipeline import FluxKontextTrajectoryV5Pipeline


def parse_strengths(text: str) -> list[float]:
    values = [float(value) for value in text.split(",") if value.strip()]
    if not values or any(value < 0 or value > 1 for value in values):
        raise ValueError("--strengths must be a non-empty comma-separated list in [0,1].")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent arbitrary-strength V5 Flux-Kontext inference.")
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--sample_index", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--strengths", default="0,0.1666666667,0.3333333333,0.5,0.6666666667,0.8333333333,1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def save_grid(images: list[Image.Image], strengths: list[float], output: Path) -> None:
    width, height = images[0].size
    canvas = Image.new("RGB", (width * len(images), height + 28), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (image, strength) in enumerate(zip(images, strengths)):
        canvas.paste(image.convert("RGB"), (index * width, 28))
        draw.text((index * width + 6, 6), f"s={strength:.3g}", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    args = parse_args()
    strengths = parse_strengths(args.strengths)
    device = torch.device("cuda")
    item = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])[0]
    source = functional.to_pil_image(item["source_pixel_values"].add(1).div(2).clamp(0, 1))
    pipeline = FluxKontextTrajectoryV5Pipeline.from_pretrained(
        args.model_path, args.adapter_path, torch_dtype=torch.bfloat16, device=device
    )
    result = pipeline(
        image=source,
        prompt=item["prompt"],
        strengths=strengths,
        generator=torch.Generator(device=device).manual_seed(args.seed),
        height=args.resolution,
        width=args.resolution,
        max_area=args.resolution**2,
        _auto_resize=False,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        output_type="pil",
    )
    save_grid(result.images[0], strengths, Path(args.output))


if __name__ == "__main__":
    main()
