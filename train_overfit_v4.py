from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from diffusers import FluxKontextPipeline

from trajectory_adapter.dataset import TrajectoryStripDataset, collate_trajectory_batch
from trajectory_adapter.trajectory_layout import repeat_over_trajectory
from trajectory_adapter.v3.metrics import adapter_gradient_statistics, adapter_residual_statistics, per_strength_gate_statistics
from trajectory_adapter.v3.perceptual_gate import VaeTokenPerStrengthGate
from trajectory_adapter.v4.adapter import FluxKontextTrajectoryAdapterV4
from trajectory_adapter.v4.config import TrajectoryAdapterV4Config
from trajectory_adapter.v4.losses import trajectory_v4_cross_rollout_loss
from trajectory_adapter.v4.rollout import build_late_sigma_pairs, flow_euler_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit the endpoint-anchored V4 trajectory adapter on one strip.")
    parser.add_argument("--stage", choices=("strength", "cross"), required=True)
    parser.add_argument("--initialize_strength_from", default=None, help="V3 Strength-only checkpoint used by the cross stage.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sample_index", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_train_steps", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--checkpoint_every", type=int, default=50)
    parser.add_argument("--diagnostic_every", type=int, default=25)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable_cudnn_sdp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--detect_anomaly", action="store_true", help="Trace the first autograd operation that emits NaN.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def encode_vae(vae, pixels: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(pixels).latent_dist.mode()
    return (latents - vae.config.shift_factor) * vae.config.scaling_factor


def pack(pipeline, latents: torch.Tensor) -> torch.Tensor:
    batch_size, channels, height, width = latents.shape
    return pipeline._pack_latents(latents, batch_size, channels, height, width)


def assert_finite_trainable_gradients(adapter: torch.nn.Module) -> None:
    non_finite = [
        name
        for name, parameter in adapter.named_parameters()
        if parameter.requires_grad and parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if non_finite:
        raise FloatingPointError(f"Non-finite adapter gradients: {', '.join(non_finite)}")


def transformer_prediction(
    pipeline,
    packed_latents: torch.Tensor,
    packed_source_repeated: torch.Tensor,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    guidance: torch.Tensor,
    text_ids: torch.Tensor,
    image_ids: torch.Tensor,
    strengths: torch.Tensor,
    sigmas: torch.Tensor,
    teacher_gate: torch.Tensor,
    timesteps: torch.Tensor,
    record_diagnostics: bool = False,
) -> torch.Tensor:
    batch_size, trajectory_length, token_count, _ = packed_latents.shape
    model_input = torch.cat([packed_latents.flatten(0, 1), packed_source_repeated], dim=1)
    prediction = pipeline.transformer(
        hidden_states=model_input,
        timestep=timesteps[:, None].expand(batch_size, trajectory_length).reshape(-1).to(dtype=torch.float32) / 1000,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        joint_attention_kwargs={
            "trajectory_strengths": strengths,
            "trajectory_sigma": sigmas[:, None].expand(batch_size, trajectory_length),
            "trajectory_edit_activation": teacher_gate,
            "trajectory_target_token_count": token_count,
            "trajectory_record_diagnostics": record_diagnostics,
        },
        return_dict=False,
    )[0][:, :token_count]
    return prediction.reshape_as(packed_latents)


def main() -> None:
    args = parse_args()
    if args.disable_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    if args.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)
    accelerator = Accelerator(mixed_precision="bf16")
    if accelerator.num_processes != 1:
        raise ValueError("One seven-frame trajectory must remain on one GPU.")
    torch.manual_seed(args.seed)

    pipeline = FluxKontextPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to(accelerator.device)
    pipeline.vae.requires_grad_(False).eval()
    pipeline.text_encoder.requires_grad_(False).eval()
    pipeline.text_encoder_2.requires_grad_(False).eval()
    pipeline.transformer.requires_grad_(False)
    if args.gradient_checkpointing:
        pipeline.transformer.enable_gradient_checkpointing()
    config = TrajectoryAdapterV4Config(hidden_size=int(pipeline.transformer.inner_dim), enable_cross_strength=args.stage == "cross")
    adapter = FluxKontextTrajectoryAdapterV4(pipeline.transformer, config)
    if args.stage == "cross":
        if args.initialize_strength_from is None:
            raise ValueError("The cross stage requires --initialize_strength_from.")
        adapter.load_strength_checkpoint(args.initialize_strength_from)
    adapter.attach().to(accelerator.device)
    adapter.set_training_stage(args.stage)
    adapter.train()

    dataset = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_trajectory_batch)
    optimizer = torch.optim.AdamW(adapter.trainable_parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    adapter, optimizer, dataloader = accelerator.prepare(adapter, optimizer, dataloader)
    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "experiment_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
        if args.stage == "cross":
            adapter.save_pretrained(output_dir / "baseline")

    batch = next(iter(dataloader))
    source_pixels = batch["source_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    target_pixels = batch["target_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    strengths = batch["strengths"].to(accelerator.device, dtype=torch.float32)
    batch_size, trajectory_length = strengths.shape
    with torch.no_grad(), accelerator.autocast():
        source_latents = encode_vae(pipeline.vae, source_pixels)
        target_latents = encode_vae(pipeline.vae, target_pixels.flatten(0, 1)).reshape(batch_size, trajectory_length, *source_latents.shape[1:])
        latent_height, latent_width = source_latents.shape[-2:]
        packed_source = pack(pipeline, source_latents)
        packed_targets = pack(pipeline, target_latents.flatten(0, 1)).reshape(batch_size, trajectory_length, -1, source_latents.shape[1] * 4)
        gate = VaeTokenPerStrengthGate(config.gate_threshold, config.gate_temperature, config.gate_smoothing_kernel)
        teacher_gate = gate.activation(pipeline.vae, packed_source, packed_targets, (args.resolution, args.resolution), pipeline.vae_scale_factor)
        teacher_gate[:, 0] = 0
        prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
            prompt=batch["prompts"],
            device=accelerator.device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )
        prompt_embeds = repeat_over_trajectory(prompt_embeds, trajectory_length)
        pooled_prompt_embeds = repeat_over_trajectory(pooled_prompt_embeds, trajectory_length)
        guidance = repeat_over_trajectory(torch.full((batch_size,), args.guidance_scale, device=accelerator.device, dtype=torch.float32), trajectory_length)
    packed_source_repeated = repeat_over_trajectory(packed_source, trajectory_length)
    target_ids = FluxKontextPipeline._prepare_latent_image_ids(batch_size * trajectory_length, latent_height // 2, latent_width // 2, accelerator.device, prompt_embeds.dtype)
    source_ids = target_ids.clone()
    source_ids[:, 0] = 1
    image_ids = torch.cat([target_ids, source_ids], dim=0)
    sigmas, timesteps, valid_pair_indices = build_late_sigma_pairs(
        pipeline.scheduler,
        args.num_inference_steps,
        config.cross_start_sigma,
        accelerator.device,
        image_seq_len=packed_targets.shape[2],
    )

    for step in range(1, args.max_train_steps + 1):
        noise = torch.randn((batch_size, 1, *target_latents.shape[2:]), device=accelerator.device, dtype=target_latents.dtype).expand_as(target_latents)
        target_velocity = noise - target_latents
        packed_velocity = pack(pipeline, target_velocity.flatten(0, 1)).reshape_as(packed_targets)
        optimizer.zero_grad(set_to_none=True)
        if args.stage == "strength":
            index = torch.randint(0, len(timesteps), (batch_size,), device=accelerator.device)
            sigma = sigmas[index].to(target_latents.dtype)
            noisy = (1.0 - sigma[:, None, None, None, None]) * target_latents + sigma[:, None, None, None, None] * noise
            packed_noisy = pack(pipeline, noisy.flatten(0, 1)).reshape_as(packed_targets)
            with accelerator.autocast():
                prediction = transformer_prediction(
                    pipeline, packed_noisy, packed_source_repeated, prompt_embeds, pooled_prompt_embeds, guidance, text_ids, image_ids,
                    strengths, sigma, teacher_gate, timesteps[index], record_diagnostics=step % args.diagnostic_every == 0,
                )
                per_strength = (prediction.float() - packed_velocity.float()).square().flatten(2).mean(-1)
                loss = (per_strength * (strengths < 1.0)).sum() / (strengths < 1.0).sum().clamp_min(1)
            accelerator.backward(loss)
            flow_value, preserve_value, trajectory_value = loss.detach(), torch.zeros_like(loss), torch.zeros_like(loss)
        else:
            pair = valid_pair_indices[torch.randint(len(valid_pair_indices), (batch_size,), device=accelerator.device)]
            sigma_high, sigma_low = sigmas[pair].to(target_latents.dtype), sigmas[pair + 1].to(target_latents.dtype)
            high_latents = (1.0 - sigma_high[:, None, None, None, None]) * target_latents + sigma_high[:, None, None, None, None] * noise
            high_packed = pack(pipeline, high_latents.flatten(0, 1)).reshape_as(packed_targets)
            with accelerator.autocast():
                first_prediction = transformer_prediction(
                    pipeline, high_packed, packed_source_repeated, prompt_embeds, pooled_prompt_embeds, guidance, text_ids, image_ids,
                    strengths, sigma_high, teacher_gate, timesteps[pair],
                )
                low_packed = flow_euler_step(high_packed, first_prediction, sigma_high, sigma_low)
                second_prediction = transformer_prediction(
                    pipeline, low_packed, packed_source_repeated, prompt_embeds, pooled_prompt_embeds, guidance, text_ids, image_ids,
                    strengths, sigma_low, teacher_gate, timesteps[pair + 1], record_diagnostics=step % args.diagnostic_every == 0,
                )
                losses = trajectory_v4_cross_rollout_loss(
                    first_prediction, second_prediction, high_packed, low_packed, packed_velocity, packed_targets, packed_source,
                    teacher_gate, sigma_high, sigma_low,
                )
            accelerator.backward(losses.loss)
            loss, flow_value, preserve_value, trajectory_value = losses.loss, losses.flow_loss, losses.preserve_loss, losses.trajectory_loss
        assert_finite_trainable_gradients(accelerator.unwrap_model(adapter))
        accelerator.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        if accelerator.is_main_process and (step == 1 or step % 10 == 0):
            print(f"step={step} loss={loss.item():.6f} flow={flow_value.item():.6f} preserve={preserve_value.item():.6f} trajectory={trajectory_value.item():.6f}", flush=True)
        if accelerator.is_main_process and step % args.diagnostic_every == 0:
            metrics = {
                "step": step, "flow_loss": flow_value.item(), "preserve_loss": preserve_value.item(),
                "trajectory_loss": trajectory_value.item(), "teacher_gate": per_strength_gate_statistics(teacher_gate),
                "gradient": adapter_gradient_statistics(accelerator.unwrap_model(adapter)),
                "residual": adapter_residual_statistics(accelerator.unwrap_model(adapter)),
            }
            (output_dir / f"diagnostics_step_{step:04d}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if accelerator.is_main_process and step % args.checkpoint_every == 0:
            accelerator.unwrap_model(adapter).save_pretrained(output_dir / f"checkpoint-{step}")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.unwrap_model(adapter).save_pretrained(output_dir / "final")


if __name__ == "__main__":
    main()
