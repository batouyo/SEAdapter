from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from trajectory_adapter.pipeline import FluxKontextTrajectoryPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a seven-point edit-strength trajectory.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output_dir", default="./outputs/inference")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def save_contact_sheet(images: list[Image.Image], strengths: tuple[float, ...], path: Path) -> None:
    label_height = 32
    sheet = Image.new("RGB", (sum(image.width for image in images), images[0].height + label_height), "white")
    draw = ImageDraw.Draw(sheet)
    x_offset = 0
    for image, strength in zip(images, strengths):
        sheet.paste(image, (x_offset, label_height))
        draw.text((x_offset + 8, 8), f"s={strength:.4f}", fill="black")
        x_offset += image.width
    sheet.save(path)


def save_gate(mask: torch.Tensor, path: Path) -> None:
    token_count = mask.shape[-1]
    side = int(token_count**0.5)
    gate = mask[0].float().reshape(side, side).mul(255).clamp(0, 255).byte().cpu().numpy()
    Image.fromarray(gate, mode="L").resize((512, 512), Image.Resampling.NEAREST).save(path)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = FluxKontextTrajectoryPipeline.from_pretrained(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        torch_dtype=torch.bfloat16,
        device="cuda",
    )
    source_image = Image.open(args.image).convert("RGB")
    if source_image.size != (args.width, args.height):
        source_image = source_image.resize((args.width, args.height), Image.Resampling.BICUBIC)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    result = pipeline(
        image=source_image,
        prompt=args.prompt,
        generator=generator,
        height=args.height,
        width=args.width,
        max_area=args.height * args.width,
        _auto_resize=False,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        output_type="pil",
    )
    images = result.images[0]
    for index, (image, strength) in enumerate(zip(images, result.strengths)):
        image.save(output_dir / f"strength_{index}_{strength:.4f}.png")
    save_contact_sheet(images, result.strengths, output_dir / "trajectory.png")
    if result.edit_mask is not None:
        save_gate(result.edit_mask, output_dir / "edit_gate.png")


if __name__ == "__main__":
    main()
