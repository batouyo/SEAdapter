from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional

from trajectory_adapter.dataset import TrajectoryStripDataset
from trajectory_adapter.trajectory_metrics import build_lpips
from trajectory_adapter.v5.metrics import trajectory_diagnostics_v5
from trajectory_adapter.v5.pipeline import FluxKontextTrajectoryV5Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full 28-step V5 evaluation against its zero-adapter native baseline.")
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--sample_index", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--strengths", default="0,0.1666666667,0.3333333333,0.5,0.6666666667,0.8333333333,1")
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--output_json", required=True)
    return parser.parse_args()


def parse_strengths(value: str) -> list[float]:
    strengths = [float(item) for item in value.split(",") if item.strip()]
    if not strengths or any(item < 0 or item > 1 for item in strengths):
        raise ValueError("strengths must be non-empty values in [0,1].")
    return strengths


def images_to_tensor(images: list[Image.Image], device: torch.device) -> torch.Tensor:
    return torch.stack([
        functional.pil_to_tensor(image.convert("RGB")).float().div(255).mul(2).sub(1) for image in images
    ]).unsqueeze(0).to(device)


def average(records: list[dict]) -> dict:
    result: dict[str, object] = {}
    for key in records[0]:
        values = [record[key] for record in records]
        if isinstance(values[0], list):
            result[key] = torch.tensor(values, dtype=torch.float64).mean(dim=0).tolist()
        else:
            result[key] = float(sum(values) / len(values))
    return result


@torch.no_grad()
def generate(adapter_path: str | None, args, source, prompt, strengths, target, source_tensor, lpips, device):
    pipeline = FluxKontextTrajectoryV5Pipeline.from_pretrained(
        args.model_path, adapter_path, torch_dtype=torch.bfloat16, device=device
    )
    metrics, frames = [], []
    for seed in [int(item) for item in args.seeds.split(",")]:
        result = pipeline(
            image=source, prompt=prompt, strengths=strengths,
            generator=torch.Generator(device=device).manual_seed(seed),
            height=args.resolution, width=args.resolution, max_area=args.resolution**2, _auto_resize=False,
            num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale, output_type="pil",
        )
        frame = images_to_tensor(result.images[0], device)
        metrics.append(trajectory_diagnostics_v5(
            frame, source_tensor, torch.tensor(strengths, device=device).unsqueeze(0), target, lpips
        ))
        frames.append(frame.cpu())
    residual = pipeline.adapter.residual_statistics()
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    return average(metrics), frames, residual


def main() -> None:
    args = parse_args()
    strengths = parse_strengths(args.strengths)
    if len(strengths) != 7:
        raise ValueError("Overfit evaluation uses the seven labelled frames; arbitrary-strength inference uses infer_trajectory_v5.py.")
    device = torch.device("cuda")
    item = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])[0]
    source = functional.to_pil_image(item["source_pixel_values"].add(1).div(2).clamp(0, 1))
    source_tensor = item["source_pixel_values"].unsqueeze(0).to(device)
    target = item["target_pixel_values"].unsqueeze(0).to(device)
    lpips = build_lpips(device)
    baseline, baseline_frames, baseline_residual = generate(
        None, args, source, item["prompt"], strengths, target, source_tensor, lpips, device
    )
    candidate, candidate_frames, candidate_residual = generate(
        args.adapter_path, args, source, item["prompt"], strengths, target, source_tensor, lpips, device
    )
    endpoint_index = strengths.index(1.0) if 1.0 in strengths else None
    s1_difference = [] if endpoint_index is None else [
        (candidate_frame[:, endpoint_index] - baseline_frame[:, endpoint_index]).abs().max().item()
        for baseline_frame, candidate_frame in zip(baseline_frames, candidate_frames)
    ]
    if s1_difference and max(s1_difference) != 0.0:
        raise AssertionError(f"V5 s=1 parity failed: {s1_difference}")
    payload = {
        "strengths": strengths,
        "baseline": baseline,
        "candidate": candidate,
        "s1_native_max_abs_per_seed": s1_difference,
        "baseline_residual": baseline_residual,
        "candidate_residual": candidate_residual,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
