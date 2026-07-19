from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from diffusers import FluxKontextPipeline

from trajectory_adapter.dataset import TrajectoryStripDataset, collate_trajectory_batch
from trajectory_adapter.training_schedule import build_training_sigma_schedule
from trajectory_adapter.trajectory_layout import repeat_over_trajectory, unflatten_trajectory
from trajectory_adapter.trajectory_metrics import build_lpips, fixed_flow_metrics, image_trajectory_metrics, write_metrics
from trajectory_adapter.v3.adapter import FluxKontextTrajectoryAdapterV3
from trajectory_adapter.v3.config import TrajectoryAdapterV3Config
from trajectory_adapter.v3.losses import trajectory_v3_flow_matching_loss
from trajectory_adapter.v3.metrics import adapter_gradient_statistics, adapter_residual_statistics, per_strength_gate_statistics
from trajectory_adapter.v3.perceptual_gate import VaeTokenPerStrengthGate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit the V3 Flux-Kontext strength trajectory adapter on one strip.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--output_dir", default="./outputs/v3_overfit_sample_7")
    parser.add_argument("--sample_index", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_train_steps", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--enable_strength_modulation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable_cross_strength", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--initialize_from_adapter",
        default=None,
        help="Load matching V3 Strength weights and leave newly enabled Cross modules zero-initialized.",
    )
    parser.add_argument("--preserve_loss_weight", type=float, default=0.0)
    parser.add_argument("--adjacent_loss_weight", type=float, default=0.0)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable_cudnn_sdp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--validation_every", type=int, default=25)
    parser.add_argument("--validation_sigma", type=float, default=0.5)
    parser.add_argument("--training_time_shift", choices=("none", "native"), default="none")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def encode_vae(vae, pixel_values: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(pixel_values).latent_dist.mode()
    return (latents - vae.config.shift_factor) * vae.config.scaling_factor


@torch.no_grad()
def decode_x0_images(pipeline: FluxKontextPipeline, x0_latents: torch.Tensor) -> torch.Tensor:
    batch_size, trajectory_length = x0_latents.shape[:2]
    vae_latents = x0_latents.flatten(0, 1) / pipeline.vae.config.scaling_factor + pipeline.vae.config.shift_factor
    images = pipeline.vae.decode(vae_latents, return_dict=False)[0]
    return images.reshape(batch_size, trajectory_length, *images.shape[1:])


def save_validation_preview(images: list[Image.Image], strengths: torch.Tensor, output_path: Path) -> None:
    label_height = 32
    sheet = Image.new("RGB", (sum(image.width for image in images), images[0].height + label_height), "white")
    draw = ImageDraw.Draw(sheet)
    x_offset = 0
    for image, strength in zip(images, strengths.tolist()):
        sheet.paste(image, (x_offset, label_height))
        draw.text((x_offset + 8, 8), f"s={strength:.4f}", fill="black")
        x_offset += image.width
    sheet.save(output_path)


def main() -> None:
    args = parse_args()
    if args.disable_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    accelerator = Accelerator(mixed_precision="bf16")
    if accelerator.num_processes != 1:
        raise ValueError("A seven-branch trajectory must stay on one GPU; use separate processes for independent ablations.")
    torch.manual_seed(args.seed)

    pipeline = FluxKontextPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipeline.to(accelerator.device)
    pipeline.vae.requires_grad_(False).eval()
    pipeline.text_encoder.requires_grad_(False).eval()
    pipeline.text_encoder_2.requires_grad_(False).eval()
    pipeline.transformer.requires_grad_(False)
    if args.gradient_checkpointing:
        pipeline.transformer.enable_gradient_checkpointing()
    config = TrajectoryAdapterV3Config(
        hidden_size=int(pipeline.transformer.inner_dim),
        enable_strength_modulation=args.enable_strength_modulation,
        enable_cross_strength=args.enable_cross_strength,
    )
    adapter = FluxKontextTrajectoryAdapterV3(pipeline.transformer, config)
    if args.initialize_from_adapter is not None:
        adapter.load_matching_weights(args.initialize_from_adapter)
    adapter.attach().to(accelerator.device)
    adapter.train()

    dataset = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_trajectory_batch)
    optimizer = torch.optim.AdamW(adapter.trainable_parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    adapter, optimizer, dataloader = accelerator.prepare(adapter, optimizer, dataloader)
    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "experiment_config.json").open("w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, ensure_ascii=False, indent=2)

    batch = next(iter(dataloader))
    source_pixels = batch["source_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    target_pixels = batch["target_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    strengths = batch["strengths"].to(accelerator.device, dtype=torch.float32)
    batch_size, trajectory_length = target_pixels.shape[:2]
    with torch.no_grad(), accelerator.autocast():
        source_latents = encode_vae(pipeline.vae, source_pixels)
        target_latents = encode_vae(pipeline.vae, target_pixels.flatten(0, 1)).reshape(
            batch_size, trajectory_length, *source_latents.shape[1:]
        )
        latent_height, latent_width = source_latents.shape[-2:]
        packed_source = FluxKontextPipeline._pack_latents(
            source_latents, batch_size, source_latents.shape[1], latent_height, latent_width
        )
        packed_targets = FluxKontextPipeline._pack_latents(
            target_latents.flatten(0, 1), batch_size * trajectory_length, target_latents.shape[2], latent_height, latent_width
        ).reshape(batch_size, trajectory_length, -1, target_latents.shape[2] * 4)
        gate = VaeTokenPerStrengthGate(config.gate_threshold, config.gate_temperature, config.gate_smoothing_kernel)
        teacher_activation = gate.activation(
            pipeline.vae,
            packed_source,
            packed_targets,
            image_size=(args.resolution, args.resolution),
            vae_scale_factor=pipeline.vae_scale_factor,
        ).to(device=accelerator.device, dtype=pipeline.transformer.dtype)
        teacher_activation[:, 0] = 0
        prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
            prompt=batch["prompts"], device=accelerator.device, num_images_per_prompt=1, max_sequence_length=512
        )
        prompt_embeds = repeat_over_trajectory(prompt_embeds, trajectory_length)
        pooled_prompt_embeds = repeat_over_trajectory(pooled_prompt_embeds, trajectory_length)
        guidance = repeat_over_trajectory(
            torch.full((batch_size,), args.guidance_scale, device=accelerator.device, dtype=torch.float32), trajectory_length
        )

    packed_source_repeated = repeat_over_trajectory(packed_source, trajectory_length)
    target_ids = FluxKontextPipeline._prepare_latent_image_ids(
        batch_size * trajectory_length, latent_height // 2, latent_width // 2, accelerator.device, prompt_embeds.dtype
    )
    source_ids = target_ids.clone()
    source_ids[:, 0] = 1
    image_ids = torch.cat([target_ids, source_ids], dim=0)
    schedule = build_training_sigma_schedule(
        pipeline.scheduler,
        args.training_time_shift,
        image_sequence_length=packed_source.shape[1],
        device=accelerator.device,
    )
    validation_sigma = torch.tensor(args.validation_sigma, device=accelerator.device, dtype=target_latents.dtype)
    if not 0.0 < args.validation_sigma <= 1.0:
        raise ValueError("validation_sigma must be in (0, 1].")
    validation_noise = torch.randn(
        (batch_size, 1, *target_latents.shape[2:]), device=accelerator.device, dtype=target_latents.dtype,
        generator=torch.Generator(device=accelerator.device).manual_seed(args.seed + 1000),
    ).expand_as(target_latents)
    validation_noisy = (1.0 - validation_sigma) * target_latents + validation_sigma * validation_noise
    validation_packed_noisy = FluxKontextPipeline._pack_latents(
        validation_noisy.flatten(0, 1), batch_size * trajectory_length, validation_noisy.shape[2], latent_height, latent_width
    )
    validation_model_input = torch.cat([validation_packed_noisy, packed_source_repeated], dim=1)
    validation_timestep = torch.full(
        (batch_size * trajectory_length,), float(validation_sigma.item()), device=accelerator.device, dtype=torch.float32
    )
    lpips_metric = build_lpips(accelerator.device) if args.validation_every else None

    for step in range(1, args.max_train_steps + 1):
        shared_noise = torch.randn(
            (batch_size, 1, *target_latents.shape[2:]), device=accelerator.device, dtype=target_latents.dtype
        )
        noise = shared_noise.expand_as(target_latents)
        indices = torch.randint(0, len(schedule.timesteps), (batch_size,), device=accelerator.device)
        timesteps = schedule.timesteps[indices]
        sigma = schedule.sigmas[indices].to(dtype=target_latents.dtype)
        sigma_expanded = sigma.view(batch_size, 1, 1, 1, 1)
        noisy_latents = (1.0 - sigma_expanded) * target_latents + sigma_expanded * noise
        target_velocity = noise - target_latents
        packed_noisy = FluxKontextPipeline._pack_latents(
            noisy_latents.flatten(0, 1), batch_size * trajectory_length, noisy_latents.shape[2], latent_height, latent_width
        ).reshape_as(packed_targets)
        packed_velocity = FluxKontextPipeline._pack_latents(
            target_velocity.flatten(0, 1), batch_size * trajectory_length, target_velocity.shape[2], latent_height, latent_width
        ).reshape_as(packed_targets)
        model_input = torch.cat([packed_noisy.flatten(0, 1), packed_source_repeated], dim=1)
        flat_timesteps = timesteps[:, None].expand(batch_size, trajectory_length).reshape(-1)
        optimizer.zero_grad(set_to_none=True)
        with accelerator.autocast():
            packed_prediction = pipeline.transformer(
                hidden_states=model_input,
                timestep=flat_timesteps / 1000,
                guidance=guidance,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=image_ids,
                joint_attention_kwargs={
                    "trajectory_strengths": strengths,
                    "trajectory_edit_activation": teacher_activation,
                    "trajectory_target_token_count": packed_noisy.shape[2],
                },
                return_dict=False,
            )[0][:, : packed_noisy.shape[2]].reshape_as(packed_targets)
            losses = trajectory_v3_flow_matching_loss(
                packed_prediction,
                packed_velocity,
                packed_noisy,
                packed_targets,
                packed_source,
                strengths,
                teacher_activation,
                sigma[:, None].expand(batch_size, trajectory_length),
                preserve_weight=args.preserve_loss_weight,
                adjacent_weight=args.adjacent_loss_weight,
            )
        accelerator.backward(losses.loss)
        accelerator.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        if accelerator.is_main_process and (step == 1 or step % 10 == 0):
            print(
                f"step={step} loss={losses.loss.item():.6f} flow={losses.flow_loss.item():.6f} "
                f"preserve={losses.preserve_loss.item():.6f} adjacent={losses.adjacent_loss.item():.6f}",
                flush=True,
            )

        if args.validation_every and step % args.validation_every == 0:
            if lpips_metric is None:
                raise RuntimeError("LPIPS was not initialized.")
            with torch.no_grad(), accelerator.autocast():
                validation_prediction_packed = pipeline.transformer(
                    hidden_states=validation_model_input,
                    timestep=validation_timestep,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=image_ids,
                    joint_attention_kwargs={
                        "trajectory_strengths": strengths,
                        "trajectory_edit_activation": teacher_activation,
                        "trajectory_target_token_count": validation_packed_noisy.shape[1],
                        "trajectory_record_diagnostics": True,
                    },
                    return_dict=False,
                )[0][:, : validation_packed_noisy.shape[1]]
                validation_prediction = FluxKontextPipeline._unpack_latents(
                    validation_prediction_packed,
                    height=args.resolution,
                    width=args.resolution,
                    vae_scale_factor=pipeline.vae_scale_factor,
                ).reshape_as(target_latents)
                validation_x0 = validation_noisy - validation_sigma * validation_prediction
                decoded = decode_x0_images(pipeline, validation_x0)
                packed_validation_x0 = FluxKontextPipeline._pack_latents(
                    validation_x0.flatten(0, 1), batch_size * trajectory_length, validation_x0.shape[2], latent_height, latent_width
                ).reshape_as(packed_targets)
                dynamic_activation = gate.activation(
                    pipeline.vae,
                    packed_source,
                    packed_validation_x0,
                    image_size=(args.resolution, args.resolution),
                    vae_scale_factor=pipeline.vae_scale_factor,
                )
                dynamic_activation[:, 0] = 0
                endpoint_indices = torch.arange(batch_size, device=accelerator.device) * trajectory_length + trajectory_length - 1
                native_endpoint = pipeline.transformer(
                    hidden_states=validation_model_input[endpoint_indices],
                    timestep=validation_timestep[endpoint_indices],
                    guidance=guidance[endpoint_indices],
                    pooled_projections=pooled_prompt_embeds[endpoint_indices],
                    encoder_hidden_states=prompt_embeds[endpoint_indices],
                    txt_ids=text_ids,
                    img_ids=image_ids,
                    return_dict=False,
                )[0][:, : validation_packed_noisy.shape[1]]
            endpoint_difference = validation_prediction_packed.reshape(batch_size, trajectory_length, *validation_prediction_packed.shape[1:])[:, -1] - native_endpoint
            metrics = image_trajectory_metrics(lpips_metric, decoded, target_pixels, source_pixels)
            metrics.update(
                fixed_flow_metrics(
                    validation_prediction,
                    validation_noise - target_latents,
                    validation_noisy,
                    validation_sigma.view(1, 1, 1, 1, 1),
                    target_latents,
                )
            )
            unwrapped = accelerator.unwrap_model(adapter)
            metrics.update(
                {
                    "native_s1_max_abs": endpoint_difference.float().abs().max().item(),
                    "native_s1_mse": endpoint_difference.float().square().mean().item(),
                    "teacher_gate": per_strength_gate_statistics(teacher_activation),
                    "dynamic_gate": per_strength_gate_statistics(dynamic_activation),
                    "gradient": adapter_gradient_statistics(unwrapped),
                    "residual": adapter_residual_statistics(unwrapped),
                }
            )
            if accelerator.is_main_process:
                write_metrics(output_dir, step, metrics)
                preview = pipeline.image_processor.postprocess(decoded.flatten(0, 1), output_type="pil")
                save_validation_preview(preview, strengths[0].detach().cpu(), output_dir / f"validation_step_{step:04d}.png")
                print(
                    f"check step={step} s1_native_max={metrics['native_s1_max_abs']:.2e} "
                    f"s0_source=({metrics['s0_source_mse']:.5f},{metrics['s0_source_lpips']:.4f}) "
                    f"cross_ratio={metrics['residual'].get('cross_to_native_attention_ratio_per_strength', [])}",
                    flush=True,
                )
        if accelerator.is_main_process and step % args.checkpoint_every == 0:
            accelerator.unwrap_model(adapter).save_pretrained(output_dir / f"checkpoint-{step}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.unwrap_model(adapter).save_pretrained(output_dir / "final")


if __name__ == "__main__":
    main()
