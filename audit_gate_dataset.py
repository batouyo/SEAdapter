from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffusers import AutoencoderKL, FluxKontextPipeline

from trajectory_adapter.dataset import TrajectoryStripDataset, collate_trajectory_batch
from trajectory_adapter.perceptual_gate import VaeTokenPerceptualGate
from trajectory_adapter.trajectory_metrics import gate_statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find trajectory samples with genuinely local Gate supervision.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--output_path", default="./outputs/gate_audit.json")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.05)
    return parser.parse_args()


@torch.no_grad()
def encode_vae(vae: AutoencoderKL, pixel_values: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(pixel_values).latent_dist.mode()
    return (latents - vae.config.shift_factor) * vae.config.scaling_factor


def main() -> None:
    args = parse_args()
    if args.max_samples <= 0:
        raise ValueError("max_samples must be positive.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained(args.model_path, subfolder="vae", torch_dtype=dtype).to(device).eval()
    vae.requires_grad_(False)
    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    gate = VaeTokenPerceptualGate(threshold=args.threshold, temperature=args.temperature)

    dataset = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution)
    sample_count = min(args.max_samples, len(dataset))
    subset = torch.utils.data.Subset(dataset, range(sample_count))
    dataloader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_trajectory_batch)
    records: list[dict[str, object]] = []

    for batch in dataloader:
        source = batch["source_pixel_values"].to(device=device, dtype=dtype)
        targets = batch["target_pixel_values"].to(device=device, dtype=dtype)
        batch_size, trajectory_length = targets.shape[:2]
        source_latents = encode_vae(vae, source)
        target_latents = encode_vae(vae, targets.flatten(0, 1)).reshape(
            batch_size, trajectory_length, *source_latents.shape[1:]
        )
        latent_height, latent_width = source_latents.shape[-2:]
        packed_source = FluxKontextPipeline._pack_latents(
            source_latents, batch_size, source_latents.shape[1], latent_height, latent_width
        )
        packed_targets = FluxKontextPipeline._pack_latents(
            target_latents.flatten(0, 1),
            batch_size * trajectory_length,
            target_latents.shape[2],
            latent_height,
            latent_width,
        ).reshape(batch_size, trajectory_length, -1, target_latents.shape[2] * 4)
        mask = gate.training_mask(
            vae,
            packed_source,
            packed_targets,
            image_size=(args.resolution, args.resolution),
            vae_scale_factor=vae_scale_factor,
        )
        for offset, metadata_index in enumerate(batch["metadata_indices"]):
            metadata = dataset.metadata[metadata_index]
            records.append(
                {
                    "metadata_index": metadata_index,
                    "image_name": metadata["image_name"],
                    "category": metadata["category"],
                    "prompt": metadata["edit_instruction"].replace("_", " "),
                    **gate_statistics(mask[offset : offset + 1]),
                }
            )
        print(f"audited={len(records)}/{sample_count}", flush=True)

    records.sort(key=lambda record: record["coverage_gt_0_5"])
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "resolution": args.resolution,
                "threshold": args.threshold,
                "temperature": args.temperature,
                "sample_count": sample_count,
                "records": records,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps(records[:10], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
