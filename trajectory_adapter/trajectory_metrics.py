from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def build_lpips(device: torch.device) -> torch.nn.Module:
    import lpips

    metric = lpips.LPIPS(net="alex", verbose=False).eval()
    metric.requires_grad_(False)
    return metric.to(device)


@torch.no_grad()
def image_trajectory_metrics(
    lpips_metric: torch.nn.Module,
    predicted_images: torch.Tensor,
    target_images: torch.Tensor,
    source_images: torch.Tensor,
) -> dict[str, object]:
    """Measure deterministic validation x0 images against their seven-frame trajectory targets."""
    if predicted_images.shape != target_images.shape:
        raise ValueError("Predicted and target images must have identical [B, K, C, H, W] shapes.")
    if source_images.shape != predicted_images[:, 0].shape:
        raise ValueError("source_images must have shape [B, C, H, W].")

    batch_size, trajectory_length = predicted_images.shape[:2]
    predicted_images = predicted_images.float().clamp(-1, 1)
    target_images = target_images.float().clamp(-1, 1)
    source_images = source_images.float().clamp(-1, 1)
    per_strength_mse = (predicted_images - target_images).square().flatten(start_dim=2).mean(dim=-1)
    per_strength_lpips = lpips_metric(
        predicted_images.flatten(0, 1), target_images.flatten(0, 1)
    ).reshape(batch_size, trajectory_length)

    predicted_delta = predicted_images[:, 1:] - predicted_images[:, :-1]
    target_delta = target_images[:, 1:] - target_images[:, :-1]
    adjacent_alignment_mse = (predicted_delta - target_delta).square().flatten(start_dim=2).mean(dim=-1)
    predicted_change_mse = predicted_delta.square().flatten(start_dim=2).mean(dim=-1)
    target_change_mse = target_delta.square().flatten(start_dim=2).mean(dim=-1)
    source_lpips = lpips_metric(predicted_images[:, 0], source_images).flatten()

    return {
        "image_mse_per_strength": per_strength_mse.mean(dim=0).cpu().tolist(),
        "image_lpips_per_strength": per_strength_lpips.mean(dim=0).cpu().tolist(),
        "s0_source_mse": (predicted_images[:, 0] - source_images).square().flatten(start_dim=1).mean(dim=-1).mean().item(),
        "s0_source_lpips": source_lpips.mean().item(),
        "adjacent_alignment_mse": adjacent_alignment_mse.mean(dim=0).cpu().tolist(),
        "predicted_adjacent_change_mse": predicted_change_mse.mean(dim=0).cpu().tolist(),
        "target_adjacent_change_mse": target_change_mse.mean(dim=0).cpu().tolist(),
    }


def gate_statistics(gate: torch.Tensor) -> dict[str, float]:
    gate = gate.float()
    return {
        "mean": gate.mean().item(),
        "coverage_gt_0_5": (gate > 0.5).float().mean().item(),
        "min": gate.min().item(),
        "max": gate.max().item(),
    }


def gate_alignment_statistics(
    teacher_gate: torch.Tensor,
    dynamic_gate: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Measure whether an inference-time Gate selects the teacher edit region."""
    if teacher_gate.shape != dynamic_gate.shape:
        raise ValueError("teacher_gate and dynamic_gate must have matching shapes.")
    teacher = teacher_gate > threshold
    dynamic = dynamic_gate > threshold
    intersection = (teacher & dynamic).float().sum()
    teacher_count = teacher.float().sum()
    dynamic_count = dynamic.float().sum()
    union = (teacher | dynamic).float().sum()
    return {
        "iou": (intersection / union.clamp_min(1.0)).item(),
        "precision": (intersection / dynamic_count.clamp_min(1.0)).item(),
        "recall": (intersection / teacher_count.clamp_min(1.0)).item(),
        "mean_absolute_error": (teacher_gate.float() - dynamic_gate.float()).abs().mean().item(),
    }


def adapter_gradient_statistics(adapter: torch.nn.Module) -> dict[str, object]:
    per_processor_sq_norm: dict[str, float] = {}
    for name, processor in adapter.processors.items():
        squared_norm = 0.0
        for parameter in processor.parameters():
            if parameter.grad is not None:
                squared_norm += parameter.grad.detach().float().square().sum().item()
        per_processor_sq_norm[name] = squared_norm

    total_squared_norm = sum(per_processor_sq_norm.values())
    if total_squared_norm == 0.0:
        return {
            "total_norm": 0.0,
            "top_processor": None,
            "top_share": 0.0,
            "effective_processor_count": 0.0,
            "per_processor_norm": {name: 0.0 for name in per_processor_sq_norm},
        }

    shares = {name: value / total_squared_norm for name, value in per_processor_sq_norm.items()}
    top_processor = max(shares, key=shares.get)
    entropy = -sum(share * math.log(share) for share in shares.values() if share > 0.0)
    return {
        "total_norm": math.sqrt(total_squared_norm),
        "top_processor": top_processor,
        "top_share": shares[top_processor],
        "effective_processor_count": math.exp(entropy),
        "per_processor_norm": {name: math.sqrt(value) for name, value in per_processor_sq_norm.items()},
    }


def adapter_residual_statistics(adapter: torch.nn.Module) -> dict[str, object]:
    """Aggregate residual sizes recorded by every selected attention processor.

    Ratios are measured against the frozen attention output at the same layer,
    so they answer whether the adapter is a small correction or has started to
    overwrite the base model.
    """
    records = [
        processor.last_diagnostics
        for processor in adapter.processors.values()
        if getattr(processor, "last_diagnostics", None) is not None
    ]
    if not records:
        return {"processor_count": 0, "total_to_base_ratio_per_strength": []}

    keys = ("strength_rms_per_strength", "cross_rms_per_strength", "total_rms_per_strength", "base_rms_per_strength")
    result: dict[str, object] = {"processor_count": len(records)}
    for key in keys:
        result[key] = torch.tensor([record[key] for record in records]).mean(dim=0).tolist()
    total = torch.tensor(result["total_rms_per_strength"])
    base = torch.tensor(result["base_rms_per_strength"])
    result["total_to_base_ratio_per_strength"] = (total / base.clamp_min(1e-12)).tolist()
    return result


@torch.no_grad()
def fixed_flow_metrics(
    model_prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    noisy_latents: torch.Tensor,
    sigmas: torch.Tensor,
    target_latents: torch.Tensor,
) -> dict[str, list[float]]:
    """Report the actual optimized quantity and its implied clean-latent error."""
    flow_mse = (model_prediction.float() - target_velocity.float()).square().flatten(start_dim=2).mean(dim=-1)
    predicted_x0 = noisy_latents.float() - sigmas.float() * model_prediction.float()
    x0_mse = (predicted_x0 - target_latents.float()).square().flatten(start_dim=2).mean(dim=-1)
    return {
        "flow_mse_per_strength": flow_mse.mean(dim=0).cpu().tolist(),
        "x0_latent_mse_per_strength": x0_mse.mean(dim=0).cpu().tolist(),
    }


def write_metrics(output_dir: Path, step: int, metrics: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {"step": step, **metrics}
    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output_dir / f"metrics_step_{step:04d}.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)


def save_gate_comparison(teacher_gate: torch.Tensor, dynamic_gate: torch.Tensor, output_path: Path) -> None:
    if teacher_gate.shape != dynamic_gate.shape:
        raise ValueError("Teacher and dynamic gates must have matching token layouts.")
    token_count = teacher_gate.shape[-1]
    side = int(token_count**0.5)
    if side * side != token_count:
        raise ValueError("Gate visualization requires a square token layout.")

    def to_image(gate: torch.Tensor) -> Image.Image:
        values = gate[0].float().reshape(side, side).mul(255).clamp(0, 255).byte().cpu().numpy()
        return Image.fromarray(values, mode="L").resize((512, 512), Image.Resampling.NEAREST).convert("RGB")

    teacher_image, dynamic_image = to_image(teacher_gate), to_image(dynamic_gate)
    canvas = Image.new("RGB", (1024, 544), "white")
    canvas.paste(teacher_image, (0, 32))
    canvas.paste(dynamic_image, (512, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "teacher gate (max target difference)", fill="black")
    draw.text((520, 8), "dynamic gate (max predicted trajectory change)", fill="black")
    canvas.save(output_path)
