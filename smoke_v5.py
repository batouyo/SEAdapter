from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from trajectory_adapter.v5.pipeline import FluxKontextTrajectoryV5Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU smoke test for V5 branch independence and non-square inference.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--adapter_path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--non_square_height", type=int, default=768)
    parser.add_argument("--num_inference_steps", type=int, default=1)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def image_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))


def max_abs(left: np.ndarray, right: np.ndarray) -> int:
    return int(np.abs(left.astype(np.int16) - right.astype(np.int16)).max())


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    source = Image.new("RGB", (args.resolution, args.resolution), (96, 128, 160))
    prompt = "Add a small red ceramic vase on the wooden table."
    pipeline = FluxKontextTrajectoryV5Pipeline.from_pretrained(
        args.model_path, args.adapter_path, torch_dtype=torch.bfloat16, device=device
    )

    def generate(strengths: list[float]) -> list[np.ndarray]:
        output = pipeline(
            image=source,
            prompt=prompt,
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
        return [image_array(image) for image in output.images[0]]

    single = generate([0.5])[0]
    grid = generate([0.2, 0.5, 0.8])
    shuffled = generate([0.8, 0.2, 0.5])
    non_square = pipeline(
        image=Image.new("RGB", (args.resolution, args.non_square_height), (96, 128, 160)),
        prompt=prompt,
        strengths=[0.5],
        generator=torch.Generator(device=device).manual_seed(args.seed),
        height=args.non_square_height,
        width=args.resolution,
        max_area=args.resolution * args.non_square_height,
        _auto_resize=False,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        output_type="pil",
    ).images[0][0]
    report = {
        "single_vs_grid_s05_max_abs": max_abs(single, grid[1]),
        "shuffled_recovered_max_abs": max(
            max_abs(grid[0], shuffled[1]),
            max_abs(grid[1], shuffled[2]),
            max_abs(grid[2], shuffled[0]),
        ),
        "non_square_size": non_square.size,
    }
    if report["single_vs_grid_s05_max_abs"] != 0 or report["shuffled_recovered_max_abs"] != 0:
        raise AssertionError(f"V5 branch independence failed: {report}")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
