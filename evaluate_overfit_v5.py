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
    parser = argparse.ArgumentParser(description="Full 28-step V5 evaluation against one fixed native reference.")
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
    if len(strengths) != 7 or any(item < 0 or item > 1 for item in strengths):
        raise ValueError("Overfit evaluation requires seven strengths in [0,1].")
    if any(right <= left for left, right in zip(strengths, strengths[1:])):
        raise ValueError("Evaluation trajectory strengths must be strictly increasing; inference may use arbitrary order.")
    if strengths[-1] != 1.0:
        raise ValueError("Evaluation requires s=1 so the frozen native-full reference is explicit.")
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
def generate(adapter_path: str | None, args, source, prompt, strengths, device):
    pipeline = FluxKontextTrajectoryV5Pipeline.from_pretrained(
        args.model_path, adapter_path, torch_dtype=torch.bfloat16, device=device
    )
    frames = []
    for seed in [int(item) for item in args.seeds.split(",")]:
        result = pipeline(
            image=source, prompt=prompt, strengths=strengths,
            generator=torch.Generator(device=device).manual_seed(seed),
            height=args.resolution, width=args.resolution, max_area=args.resolution**2, _auto_resize=False,
            num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale, output_type="pil",
        )
        frames.append(images_to_tensor(result.images[0], device).cpu())
    residual = pipeline.adapter.residual_statistics()
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    return frames, residual


def main() -> None:
    args = parse_args()
    strengths = parse_strengths(args.strengths)
    device = torch.device("cuda")
    item = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])[0]
    source = functional.to_pil_image(item["source_pixel_values"].add(1).div(2).clamp(0, 1))
    source_tensor = item["source_pixel_values"].unsqueeze(0).to(device)
    target = item["target_pixel_values"].unsqueeze(0).to(device)
    strengths_tensor = torch.tensor(strengths, device=device).unsqueeze(0)
    lpips = build_lpips(device)

    # Generate native baseline first. Its s=1 image is the sole full-reference
    # for both baseline and candidate at the same seed.
    baseline_frames, baseline_residual = generate(None, args, source, item["prompt"], strengths, device)
    candidate_frames, candidate_residual = generate(args.adapter_path, args, source, item["prompt"], strengths, device)
    endpoint_index = len(strengths) - 1
    baseline_metrics, candidate_metrics, s1_difference = [], [], []
    for baseline_frame, candidate_frame in zip(baseline_frames, candidate_frames):
        native_full_reference = baseline_frame[:, endpoint_index].to(device).detach()
        baseline = baseline_frame.to(device)
        candidate = candidate_frame.to(device)
        baseline_metrics.append(trajectory_diagnostics_v5(
            baseline, strengths_tensor, source_tensor, native_full_reference, target, lpips
        ))
        candidate_metrics.append(trajectory_diagnostics_v5(
            candidate, strengths_tensor, source_tensor, native_full_reference, target, lpips
        ))
        s1_difference.append((candidate[:, endpoint_index] - native_full_reference).abs().max().item())
    if max(s1_difference) != 0.0:
        raise AssertionError(f"V5 s=1 parity failed: {s1_difference}")

    payload = {
        "strengths": strengths,
        "baseline": average(baseline_metrics),
        "candidate": average(candidate_metrics),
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
