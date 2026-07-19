from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from diffusers import FluxKontextPipeline

from trajectory_adapter.adapter import FluxKontextTrajectoryAdapter
from trajectory_adapter.config import TrajectoryAdapterConfig
from trajectory_adapter.dataset import TrajectoryStripDataset, collate_trajectory_batch
from trajectory_adapter.losses import trajectory_flow_matching_loss
from trajectory_adapter.perceptual_gate import VaeTokenPerceptualGate
from trajectory_adapter.trajectory_layout import repeat_over_trajectory, unflatten_trajectory
from trajectory_adapter.trajectory_metrics import (
    adapter_gradient_statistics,
    adapter_residual_statistics,
    build_lpips,
    fixed_flow_metrics,
    gate_alignment_statistics,
    gate_statistics,
    image_trajectory_metrics,
    save_gate_comparison,
    write_metrics,
)
from trajectory_adapter.training_schedule import build_training_sigma_schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit the Flux-Kontext trajectory adapter on one 7-frame strip.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument(
        "--dataset_root",
        "--dataset_path",
        dest="dataset_root",
        default="/data15/hyp/dataset/continuous_kontext_sample_hf",
    )
    parser.add_argument("--output_dir", default="./outputs/overfit_sample_8")
    parser.add_argument("--sample_index", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_train_steps", type=int, default=2000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument(
        "--cross_alpha_lr_multiplier",
        type=float,
        default=1.0,
        help=(
            "Multiplier only for V2 Cross output scales. A zero-initialized Cross "
            "branch otherwise trains only these scales on its first updates."
        ),
    )
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep Flux gradient checkpointing enabled by default; expose a diagnostic switch for kernel failures.",
    )
    parser.add_argument(
        "--disable_cudnn_sdp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Avoid the cuDNN MHA graph backend, which fails for this seven-branch checkpointed workload on H20.",
    )
    parser.add_argument(
        "--delta_loss_weight",
        type=float,
        default=0.0,
        help="Weight for interior adjacent-strength deltas. V2 starts at zero to isolate Cross-Strength causally.",
    )
    parser.add_argument(
        "--enable_cross_strength",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Cross-Strength Attention. Disable it to isolate independent strength conditioning.",
    )
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--checkpoint_every", type=int, default=250)
    parser.add_argument("--validation_every", type=int, default=25)
    parser.add_argument("--validation_sigma_index", type=int, default=500)
    parser.add_argument(
        "--validation_sigma",
        type=float,
        default=None,
        help="Fixed physical sigma for comparable validation. Defaults to the selected grid index.",
    )
    parser.add_argument(
        "--training_time_shift",
        choices=("none", "native"),
        default="none",
        help="Use Flux's resolution-dependent native shift over the full 1,000-point training grid.",
    )
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def encode_vae(vae, pixel_values: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(pixel_values).latent_dist.mode()
    return (latents - vae.config.shift_factor) * vae.config.scaling_factor


def save_validation_preview(
    predicted_images: list[Image.Image],
    target_images: list[Image.Image],
    strengths: torch.Tensor,
    sigma: float,
    output_path: Path,
) -> None:
    label_height = 44
    width = sum(image.width for image in predicted_images)
    row_height = predicted_images[0].height
    sheet = Image.new("RGB", (width, label_height + 2 * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    x_offset = 0
    for predicted, target, strength in zip(predicted_images, target_images, strengths.tolist()):
        sheet.paste(predicted, (x_offset, label_height))
        sheet.paste(target, (x_offset, label_height + row_height))
        draw.text((x_offset + 8, 6), f"s={strength:.4f}", fill="black")
        x_offset += predicted.width
    draw.text((8, 24), f"predicted x0 (top), target (bottom), sigma={sigma:.4f}", fill="black")
    sheet.save(output_path)


@torch.no_grad()
def decode_x0_images(pipeline: FluxKontextPipeline, x0_latents: torch.Tensor) -> torch.Tensor:
    batch_size, trajectory_length = x0_latents.shape[:2]
    vae_latents = (
        x0_latents.flatten(0, 1) / pipeline.vae.config.scaling_factor + pipeline.vae.config.shift_factor
    )
    images = pipeline.vae.decode(vae_latents, return_dict=False)[0]
    return images.reshape(batch_size, trajectory_length, *images.shape[1:])


def main() -> None:
    args = parse_args()
    if args.disable_cudnn_sdp:
        # This changes only the implementation selected for scaled dot-product
        # attention. The attention operation and model weights are unchanged.
        torch.backends.cuda.enable_cudnn_sdp(False)
    accelerator = Accelerator(mixed_precision="bf16")
    if accelerator.num_processes != 1:
        raise ValueError("A full seven-branch trajectory must stay on one process; launch this script with one GPU.")
    torch.manual_seed(args.seed)

    pipeline = FluxKontextPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipeline.to(accelerator.device)
    pipeline.vae.requires_grad_(False).eval()
    pipeline.text_encoder.requires_grad_(False).eval()
    pipeline.text_encoder_2.requires_grad_(False).eval()
    pipeline.transformer.requires_grad_(False)
    if args.gradient_checkpointing:
        pipeline.transformer.enable_gradient_checkpointing()

    config = TrajectoryAdapterConfig(
        hidden_size=int(pipeline.transformer.inner_dim),
        enable_cross_strength=args.enable_cross_strength,
    )
    adapter = FluxKontextTrajectoryAdapter(pipeline.transformer, config).attach()
    adapter.to(accelerator.device)
    adapter.train()

    dataset = TrajectoryStripDataset(
        args.dataset_root,
        image_size=args.resolution,
        sample_indices=[args.sample_index],
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_trajectory_batch)
    named_trainable = [(name, parameter) for name, parameter in adapter.named_parameters() if parameter.requires_grad]
    cross_alpha_parameters = [
        parameter
        for name, parameter in named_trainable
        if name.endswith("cross_strength.alpha_unconstrained")
    ]
    other_parameters = [
        parameter
        for name, parameter in named_trainable
        if not name.endswith("cross_strength.alpha_unconstrained")
    ]
    optimizer_groups = [{"params": other_parameters, "lr": args.learning_rate}]
    if cross_alpha_parameters:
        optimizer_groups.append(
            {
                "params": cross_alpha_parameters,
                "lr": args.learning_rate * args.cross_alpha_lr_multiplier,
            }
        )
    elif args.cross_alpha_lr_multiplier != 1.0:
        raise ValueError("--cross_alpha_lr_multiplier requires --enable_cross_strength.")
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=args.weight_decay)
    adapter, optimizer, dataloader = accelerator.prepare(adapter, optimizer, dataloader)
    training_scheduler = pipeline.scheduler
    perceptual_gate = VaeTokenPerceptualGate(
        threshold=config.gate_threshold,
        temperature=config.gate_temperature,
        smoothing_kernel=config.gate_smoothing_kernel,
    )
    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, ensure_ascii=False, indent=2)

    # This script intentionally overfits one trajectory. All frozen conditions
    # are encoded once, leaving each optimization step to train only the adapter.
    batch = next(iter(dataloader))
    source_pixels = batch["source_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    target_pixels = batch["target_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    strengths = batch["strengths"].to(accelerator.device, dtype=torch.float32)
    batch_size, trajectory_length = target_pixels.shape[:2]
    with torch.no_grad(), accelerator.autocast():
        source_latents = encode_vae(pipeline.vae, source_pixels)
        target_latents = encode_vae(
            pipeline.vae, target_pixels.flatten(0, 1)
        ).reshape(batch_size, trajectory_length, *source_latents.shape[1:])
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
        teacher_mask = perceptual_gate.training_mask(
            pipeline.vae,
            packed_source,
            packed_targets,
            image_size=(args.resolution, args.resolution),
            vae_scale_factor=pipeline.vae_scale_factor,
        ).to(device=accelerator.device, dtype=pipeline.transformer.dtype)
        prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
            prompt=batch["prompts"],
            device=accelerator.device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )
        prompt_embeds = repeat_over_trajectory(prompt_embeds, trajectory_length)
        pooled_prompt_embeds = repeat_over_trajectory(pooled_prompt_embeds, trajectory_length)
        guidance = torch.full(
            (batch_size,), args.guidance_scale, device=accelerator.device, dtype=torch.float32
        )
        guidance = repeat_over_trajectory(guidance, trajectory_length)

    packed_source_repeated = repeat_over_trajectory(packed_source, trajectory_length)
    target_ids = FluxKontextPipeline._prepare_latent_image_ids(
        batch_size * trajectory_length,
        latent_height // 2,
        latent_width // 2,
        accelerator.device,
        prompt_embeds.dtype,
    )
    source_ids = target_ids.clone()
    source_ids[:, 0] = 1
    image_ids = torch.cat([target_ids, source_ids], dim=0)

    training_schedule = build_training_sigma_schedule(
        training_scheduler,
        args.training_time_shift,
        image_sequence_length=packed_source.shape[1],
        device=accelerator.device,
    )
    training_timesteps = training_schedule.timesteps
    training_sigmas = training_schedule.sigmas
    if accelerator.is_main_process:
        with (output_dir / "training_schedule.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "mode": args.training_time_shift,
                    "dynamic_shift_mu": training_schedule.dynamic_shift_mu,
                    "sigma_first": float(training_sigmas[0].item()),
                    "sigma_mid": float(training_sigmas[len(training_sigmas) // 2].item()),
                    "sigma_last": float(training_sigmas[-1].item()),
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

    if not 0 <= args.validation_sigma_index < len(training_timesteps):
        raise ValueError(
            f"validation_sigma_index must be in [0, {len(training_timesteps) - 1}], got {args.validation_sigma_index}."
        )
    validation_generator = torch.Generator(device=accelerator.device).manual_seed(args.seed + 1_000)
    validation_noise = torch.randn(
        (batch_size, 1, *target_latents.shape[2:]),
        device=accelerator.device,
        dtype=target_latents.dtype,
        generator=validation_generator,
    ).expand_as(target_latents)
    if args.validation_sigma is None:
        validation_sigma = training_sigmas[args.validation_sigma_index].to(dtype=target_latents.dtype)
    else:
        if not 0.0 < args.validation_sigma <= 1.0:
            raise ValueError("validation_sigma must be in (0, 1].")
        validation_sigma = torch.tensor(args.validation_sigma, device=accelerator.device, dtype=target_latents.dtype)
    validation_sigmas = validation_sigma.view(1, 1, 1, 1, 1).expand(batch_size, 1, 1, 1, 1)
    validation_timesteps = (validation_sigma.float() * 1000).expand(batch_size)
    validation_noisy_latents = (1.0 - validation_sigmas) * target_latents + validation_sigmas * validation_noise
    validation_packed_noisy = FluxKontextPipeline._pack_latents(
        validation_noisy_latents.flatten(0, 1),
        batch_size * trajectory_length,
        validation_noisy_latents.shape[2],
        latent_height,
        latent_width,
    )
    validation_model_input = torch.cat([validation_packed_noisy, packed_source_repeated], dim=1)
    validation_flat_timesteps = validation_timesteps[:, None].expand(batch_size, trajectory_length).reshape(-1)
    lpips_metric = build_lpips(accelerator.device) if args.validation_every > 0 else None

    initial_loss = None
    for step in range(1, args.max_train_steps + 1):
        shared_noise = torch.randn(
            (batch_size, 1, *target_latents.shape[2:]),
            device=accelerator.device,
            dtype=target_latents.dtype,
        )
        noise = shared_noise.expand_as(target_latents)
        timestep_indices = torch.randint(0, len(training_timesteps), (batch_size,), device=accelerator.device)
        timesteps = training_timesteps[timestep_indices]
        sigmas = training_sigmas[timestep_indices].to(dtype=target_latents.dtype).view(batch_size, 1, 1, 1, 1)
        noisy_latents = (1.0 - sigmas) * target_latents + sigmas * noise
        target_velocity = noise - target_latents
        packed_noisy = FluxKontextPipeline._pack_latents(
            noisy_latents.flatten(0, 1),
            batch_size * trajectory_length,
            noisy_latents.shape[2],
            latent_height,
            latent_width,
        )
        latent_model_input = torch.cat([packed_noisy, packed_source_repeated], dim=1)
        flat_timesteps = timesteps[:, None].expand(batch_size, trajectory_length).reshape(-1)

        optimizer.zero_grad(set_to_none=True)
        with accelerator.autocast():
            packed_prediction = pipeline.transformer(
                hidden_states=latent_model_input,
                timestep=flat_timesteps / 1000,
                guidance=guidance,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=image_ids,
                joint_attention_kwargs={
                    "trajectory_strengths": strengths,
                    "trajectory_edit_mask": teacher_mask,
                    "trajectory_target_token_count": packed_noisy.shape[1],
                    "trajectory_text_token_count": prompt_embeds.shape[1],
                },
                return_dict=False,
            )[0][:, : packed_noisy.shape[1]]
            model_prediction = FluxKontextPipeline._unpack_latents(
                packed_prediction,
                height=args.resolution,
                width=args.resolution,
                vae_scale_factor=pipeline.vae_scale_factor,
            ).reshape_as(target_velocity)
            losses = trajectory_flow_matching_loss(
            model_prediction,
            target_velocity,
            strengths,
            delta_weight=args.delta_loss_weight,
        )
        accelerator.backward(losses.loss)
        should_check = args.validation_every > 0 and step % args.validation_every == 0
        gradient_report = None
        if accelerator.is_main_process and should_check:
            gradient_report = adapter_gradient_statistics(accelerator.unwrap_model(adapter))
        accelerator.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()

        current_loss = losses.loss.detach().float().item()
        initial_loss = current_loss if initial_loss is None else initial_loss
        if accelerator.is_main_process and (step == 1 or step % args.log_every == 0):
            print(
                f"step={step} loss={current_loss:.6f} flow={losses.flow_loss.item():.6f} "
                f"delta={losses.delta_loss.item():.6f} fixed_endpoint={losses.endpoint_loss.item():.6f} "
                f"relative={current_loss / max(initial_loss, 1e-8):.4f}",
                flush=True,
            )
        if accelerator.is_main_process and should_check:
            if lpips_metric is None or gradient_report is None:
                raise RuntimeError("Validation metrics were not initialized.")
            with torch.no_grad(), accelerator.autocast():
                validation_packed_prediction = pipeline.transformer(
                    hidden_states=validation_model_input,
                    timestep=validation_flat_timesteps / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=image_ids,
                    joint_attention_kwargs={
                        "trajectory_strengths": strengths,
                        "trajectory_edit_mask": teacher_mask,
                        "trajectory_target_token_count": validation_packed_noisy.shape[1],
                        "trajectory_text_token_count": prompt_embeds.shape[1],
                        "trajectory_record_diagnostics": True,
                    },
                    return_dict=False,
                )[0][:, : validation_packed_noisy.shape[1]]
                validation_prediction = FluxKontextPipeline._unpack_latents(
                    validation_packed_prediction,
                    height=args.resolution,
                    width=args.resolution,
                    vae_scale_factor=pipeline.vae_scale_factor,
                ).reshape_as(target_latents)
                validation_x0 = validation_noisy_latents - validation_sigmas * validation_prediction
                decoded = decode_x0_images(pipeline, validation_x0)
                packed_validation_x0 = FluxKontextPipeline._pack_latents(
                    validation_x0.flatten(0, 1),
                    batch_size * trajectory_length,
                    validation_x0.shape[2],
                    latent_height,
                    latent_width,
                ).reshape(batch_size, trajectory_length, -1, validation_x0.shape[2] * 4)
                dynamic_gate = perceptual_gate.inference_mask(
                    pipeline.vae,
                    packed_validation_x0,
                    packed_source,
                    image_size=(args.resolution, args.resolution),
                    vae_scale_factor=pipeline.vae_scale_factor,
                )
                endpoint_indices = torch.arange(batch_size, device=accelerator.device) * trajectory_length + (
                    trajectory_length - 1
                )
                native_endpoint_prediction = pipeline.transformer(
                    hidden_states=validation_model_input[endpoint_indices],
                    timestep=validation_timesteps / 1000,
                    guidance=guidance[endpoint_indices],
                    pooled_projections=pooled_prompt_embeds[endpoint_indices],
                    encoder_hidden_states=prompt_embeds[endpoint_indices],
                    txt_ids=text_ids,
                    img_ids=image_ids,
                    return_dict=False,
                )[0][:, : validation_packed_noisy.shape[1]]

            metrics = image_trajectory_metrics(lpips_metric, decoded, target_pixels, source_pixels)
            metrics.update(
                fixed_flow_metrics(
                    validation_prediction,
                    validation_noise.expand_as(target_latents) - target_latents,
                    validation_noisy_latents,
                    validation_sigmas,
                    target_latents,
                )
            )
            adapter_endpoint_prediction = unflatten_trajectory(
                validation_packed_prediction, trajectory_length
            )[:, -1]
            endpoint_difference = adapter_endpoint_prediction.float() - native_endpoint_prediction.float()
            metrics.update(
                {
                    "validation_sigma": float(validation_sigma.item()),
                    "native_s1_max_abs": endpoint_difference.abs().max().item(),
                    "native_s1_mse": endpoint_difference.square().mean().item(),
                    "teacher_gate": gate_statistics(teacher_mask),
                    "dynamic_gate": gate_statistics(dynamic_gate),
                    "gate_alignment": gate_alignment_statistics(teacher_mask, dynamic_gate),
                    "gradient": gradient_report,
                    "residual": adapter_residual_statistics(accelerator.unwrap_model(adapter)),
                }
            )
            write_metrics(output_dir, step, metrics)
            save_gate_comparison(teacher_mask, dynamic_gate, output_dir / f"gate_step_{step:04d}.png")
            predicted_images = pipeline.image_processor.postprocess(decoded.flatten(0, 1), output_type="pil")
            target_images = pipeline.image_processor.postprocess(target_pixels.flatten(0, 1), output_type="pil")
            save_validation_preview(
                predicted_images,
                target_images,
                strengths[0].detach().cpu(),
                float(validation_sigma.item()),
                output_dir / f"validation_step_{step:04d}.png",
            )
            trainable_mse = ", ".join(f"{value:.5f}" for value in metrics["image_mse_per_strength"][:-1])
            trainable_lpips = ", ".join(f"{value:.4f}" for value in metrics["image_lpips_per_strength"][:-1])
            dynamic_gate_stats = metrics["dynamic_gate"]
            print(
                f"check step={step} mse[s0..s5]={trainable_mse} lpips[s0..s5]={trainable_lpips} "
                f"s0_source=({metrics['s0_source_mse']:.5f},{metrics['s0_source_lpips']:.4f}) "
                f"s1_native_max={metrics['native_s1_max_abs']:.2e} "
                f"dynamic_gate=(mean={dynamic_gate_stats['mean']:.3f},cover={dynamic_gate_stats['coverage_gt_0_5']:.3f}) "
                f"grad_top={gradient_report['top_processor']}:{gradient_report['top_share']:.3f} "
                f"grad_effective={gradient_report['effective_processor_count']:.2f}",
                flush=True,
            )
        if accelerator.is_main_process and step % args.checkpoint_every == 0:
            accelerator.unwrap_model(adapter).save_pretrained(output_dir / f"checkpoint-{step}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.unwrap_model(adapter).save_pretrained(output_dir / "final")


if __name__ == "__main__":
    main()
