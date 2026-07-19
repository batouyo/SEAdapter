from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional

from trajectory_adapter.dataset import TrajectoryStripDataset
from trajectory_adapter.trajectory_metrics import build_lpips, image_trajectory_metrics
from trajectory_adapter.v4.pipeline import FluxKontextTrajectoryV4Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired full-inference V4 overfit evaluation.")
    parser.add_argument("--baseline_adapter", required=True)
    parser.add_argument("--candidate_adapter", required=True)
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--sample_index", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--output_json", required=True)
    return parser.parse_args()


def as_tensor(images: list[Image.Image], device: torch.device) -> torch.Tensor:
    values = [functional.pil_to_tensor(image.convert("RGB")).float().div(255).mul(2).sub(1) for image in images]
    return torch.stack(values).unsqueeze(0).to(device)


def average(reports: list[dict]) -> dict:
    result = {}
    for key in reports[0]:
        values = [report[key] for report in reports]
        if isinstance(values[0], list):
            result[key] = torch.tensor(values, dtype=torch.float64).mean(dim=0).tolist()
        else:
            result[key] = float(sum(values) / len(values))
    return result


def mean(values: list[float], start: int, end: int) -> float:
    return float(sum(values[start:end]) / (end - start))


def acceptance(baseline: dict, candidate: dict, endpoint_differences: list[float]) -> dict:
    baseline_mse = mean(baseline["image_mse_per_strength"], 1, 6)
    candidate_mse = mean(candidate["image_mse_per_strength"], 1, 6)
    baseline_lpips = mean(baseline["image_lpips_per_strength"], 1, 6)
    candidate_lpips = mean(candidate["image_lpips_per_strength"], 1, 6)
    baseline_adjacent = mean(baseline["adjacent_alignment_mse"], 0, 6)
    candidate_adjacent = mean(candidate["adjacent_alignment_mse"], 0, 6)
    checks = {
        "s1_exact": max(endpoint_differences) == 0.0,
        "s0_mse_within_one_percent": candidate["s0_source_mse"] <= 1.01 * baseline["s0_source_mse"],
        "s0_lpips_within_one_percent": candidate["s0_source_lpips"] <= 1.01 * baseline["s0_source_lpips"],
        "interior_mse_improves_five_percent": candidate_mse <= 0.95 * baseline_mse,
        "interior_lpips_improves_five_percent": candidate_lpips <= 0.95 * baseline_lpips,
        "adjacent_alignment_improves_five_percent": candidate_adjacent <= 0.95 * baseline_adjacent,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "baseline_intermediate_mse": baseline_mse,
        "candidate_intermediate_mse": candidate_mse,
        "baseline_intermediate_lpips": baseline_lpips,
        "candidate_intermediate_lpips": candidate_lpips,
        "baseline_adjacent_alignment": baseline_adjacent,
        "candidate_adjacent_alignment": candidate_adjacent,
    }


@torch.no_grad()
def generate(adapter_path: str, args: argparse.Namespace, source: Image.Image, prompt: str, target: torch.Tensor, source_tensor: torch.Tensor, lpips, device):
    pipeline = FluxKontextTrajectoryV4Pipeline.from_pretrained(args.model_path, adapter_path, torch_dtype=torch.bfloat16, device=device)
    reports, frames = [], []
    for seed in [int(value) for value in args.seeds.split(",")]:
        result = pipeline(image=source, prompt=prompt, generator=torch.Generator(device=device).manual_seed(seed), height=args.resolution, width=args.resolution, max_area=args.resolution ** 2, _auto_resize=False, num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale, output_type="pil")
        tensor = as_tensor(result.images[0], device)
        reports.append(image_trajectory_metrics(lpips, tensor, target, source_tensor))
        frames.append(tensor.cpu())
    residual = {"final_step": __import__("trajectory_adapter.v3.metrics", fromlist=["adapter_residual_statistics"]).adapter_residual_statistics(pipeline.adapter)}
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    return average(reports), frames, residual


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    dataset = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])
    item = dataset[0]
    source = functional.to_pil_image(item["source_pixel_values"].add(1).div(2).clamp(0, 1))
    target = item["target_pixel_values"].unsqueeze(0).to(device)
    source_tensor = item["source_pixel_values"].unsqueeze(0).to(device)
    lpips = build_lpips(device)
    baseline, baseline_frames, baseline_trace = generate(args.baseline_adapter, args, source, item["prompt"], target, source_tensor, lpips, device)
    candidate, candidate_frames, candidate_trace = generate(args.candidate_adapter, args, source, item["prompt"], target, source_tensor, lpips, device)
    endpoint = [(candidate_frame[:, -1] - baseline_frame[:, -1]).abs().max().item() for baseline_frame, candidate_frame in zip(baseline_frames, candidate_frames)]
    payload = {
        "baseline": baseline, "candidate": candidate, "s1_max_abs_per_seed": endpoint,
        "baseline_trace": baseline_trace, "candidate_trace": candidate_trace,
        "acceptance": acceptance(baseline, candidate, endpoint),
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
