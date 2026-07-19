from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from trajectory_adapter.v3.pipeline import FluxKontextTrajectoryV3Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a V3 seven-point edit-strength trajectory.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output_dir", default="./outputs/v3_inference")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def save_contact_sheet(images: list[Image.Image], strengths: tuple[float, ...], path: Path) -> None:
    sheet = Image.new("RGB", (sum(image.width for image in images), images[0].height + 32), "white")
    draw = ImageDraw.Draw(sheet)
    x_offset = 0
    for image, strength in zip(images, strengths):
        sheet.paste(image, (x_offset, 32))
        draw.text((x_offset + 8, 8), f"s={strength:.4f}", fill="black")
        x_offset += image.width
    sheet.save(path)


def save_gates(edit_activation: torch.Tensor, output_dir: Path) -> None:
    side = int(edit_activation.shape[-1] ** 0.5)
    for index, gate in enumerate(edit_activation[0]):
        image = gate.float().reshape(side, side).mul(255).clamp(0, 255).byte().cpu().numpy()
        Image.fromarray(image, mode="L").resize((512, 512), Image.Resampling.NEAREST).save(output_dir / f"gate_{index}.png")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = FluxKontextTrajectoryV3Pipeline.from_pretrained(
        args.model_path, args.adapter_path, torch_dtype=torch.bfloat16, device="cuda"
    )
    source = Image.open(args.image).convert("RGB")
    if source.size != (args.width, args.height):
        source = source.resize((args.width, args.height), Image.Resampling.BICUBIC)
    result = pipeline(
        image=source,
        prompt=args.prompt,
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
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
    if result.edit_activation is not None:
        save_gates(result.edit_activation, output_dir)


if __name__ == "__main__":
    main()
