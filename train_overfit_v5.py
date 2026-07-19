from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from diffusers import FluxKontextPipeline
from diffusers.pipelines.flux.pipeline_flux_kontext import calculate_shift, retrieve_timesteps

from trajectory_adapter.dataset import TrajectoryStripDataset, collate_trajectory_batch
from trajectory_adapter.trajectory_layout import repeat_over_trajectory
from trajectory_adapter.v5.adapter import FluxKontextStrengthSuppressionAdapterV5
from trajectory_adapter.v5.config import TrajectoryAdapterV5Config
from trajectory_adapter.v5.losses import TrajectoryLossV5
from trajectory_adapter.v5.runtime import assert_diffusers_revision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit the independent V5 continuous-strength adapter on one real trajectory.")
    parser.add_argument("--model_path", default="/data15/hyp/weight/FLUX.1-Kontext-dev")
    parser.add_argument("--dataset_root", default="/data15/hyp/dataset/continuous_kontext_sample_hf")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sample_index", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_train_steps", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--train_strength_count", type=int, default=7, help="2..7; endpoints are retained and interiors are sampled.")
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--checkpoint_every", type=int, default=50)
    parser.add_argument("--diagnostic_every", type=int, default=25)
    parser.add_argument("--parity_every", type=int, default=25)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable_cudnn_sdp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def encode_vae(vae, pixels: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(pixels).latent_dist.mode()
    return (latents - vae.config.shift_factor) * vae.config.scaling_factor


def pack(pipeline, latents: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = latents.shape
    return pipeline._pack_latents(latents, batch, channels, height, width)


def configure_flux_schedule(scheduler, num_inference_steps: int, device: torch.device, image_seq_len: int):
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    retrieve_timesteps(scheduler, num_inference_steps=num_inference_steps, device=device, sigmas=sigmas, mu=mu)
    return scheduler.sigmas.to(device=device, dtype=torch.float32), scheduler.timesteps.to(device=device)


def choose_strength_indices(total: int, requested: int, device: torch.device) -> torch.Tensor:
    if not 2 <= requested <= total:
        raise ValueError("train_strength_count must lie in [2, 7].")
    if requested == total:
        return torch.arange(total, device=device)
    interior = torch.randperm(total - 2, device=device)[: requested - 2] + 1
    return torch.cat([torch.zeros(1, dtype=torch.long, device=device), interior, torch.tensor([total - 1], device=device)]).sort().values


def predict(
    pipeline,
    packed_noisy: torch.Tensor,
    packed_source_repeated: torch.Tensor,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    guidance: torch.Tensor,
    text_ids: torch.Tensor,
    image_ids: torch.Tensor,
    strengths: torch.Tensor,
    timesteps: torch.Tensor,
    record_diagnostics: bool,
) -> torch.Tensor:
    batch, count, token_count, _ = packed_noisy.shape
    prediction = pipeline.transformer(
        hidden_states=torch.cat([packed_noisy.flatten(0, 1), packed_source_repeated], dim=1),
        timestep=timesteps[:, None].expand(batch, count).reshape(-1).to(torch.float32) / 1000,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        joint_attention_kwargs={
            "trajectory_strengths": strengths,
            "trajectory_pooled_prompt_embeds": pooled_prompt_embeds,
            "trajectory_target_token_count": token_count,
            "trajectory_record_diagnostics": record_diagnostics,
        },
        return_dict=False,
    )[0][:, :token_count]
    return prediction.reshape_as(packed_noisy)


@torch.no_grad()
def native_progress_full_reference(
    adapter: FluxKontextStrengthSuppressionAdapterV5,
    pipeline,
    packed_full_noisy: torch.Tensor,
    packed_source: torch.Tensor,
    prompt_once: torch.Tensor,
    pooled_once: torch.Tensor,
    guidance_once: torch.Tensor,
    text_ids: torch.Tensor,
    image_ids: torch.Tensor,
    sigma: torch.Tensor,
    timesteps: torch.Tensor,
) -> torch.Tensor:
    """Compute the detached native s=1 x0 reference for the current noise level."""

    adapter.detach()
    try:
        native_velocity = pipeline.transformer(
            hidden_states=torch.cat([packed_full_noisy, packed_source], dim=1),
            timestep=timesteps.to(torch.float32) / 1000,
            guidance=guidance_once,
            pooled_projections=pooled_once,
            encoder_hidden_states=prompt_once,
            txt_ids=text_ids,
            img_ids=image_ids,
            return_dict=False,
        )[0][:, : packed_full_noisy.shape[1]]
    finally:
        adapter.attach()
    return (packed_full_noisy.float() - sigma[:, None, None].float() * native_velocity.float()).detach()


@torch.no_grad()
def assert_s1_parity(
    adapter: FluxKontextStrengthSuppressionAdapterV5,
    pipeline,
    packed_noisy: torch.Tensor,
    packed_source_repeated: torch.Tensor,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    guidance: torch.Tensor,
    text_ids: torch.Tensor,
    image_ids: torch.Tensor,
    strengths: torch.Tensor,
    timesteps: torch.Tensor,
) -> float:
    endpoint = torch.nonzero(strengths[0] == 1.0, as_tuple=False).flatten()
    if endpoint.numel() != 1 or not torch.all(strengths[:, endpoint.item()] == 1.0):
        raise ValueError("V5 parity requires one s=1 endpoint in every trajectory.")
    index = endpoint.item()
    batch = strengths.shape[0]
    count = strengths.shape[1]
    # Flux position IDs are [sequence, 3], not batched.  The same target/source
    # sequence IDs apply to every independent strength branch.
    native_image_ids = image_ids
    # Re-evaluate the *current full K-branch batch* under no-grad.  Comparing
    # this fresh result avoids mixing a pre-optimizer checkpointed forward with
    # a post-optimizer native reference, while still testing the required
    # batched trajectory path rather than a special single-strength shortcut.
    adapted = predict(
        pipeline, packed_noisy, packed_source_repeated, prompt_embeds,
        pooled_prompt_embeds, guidance, text_ids, image_ids, strengths,
        timesteps, record_diagnostics=False,
    )
    adapter.detach()
    try:
        native = pipeline.transformer(
            # Keep exactly the same [B,K] vectorized batch for the native
            # reference.  This isolates adapter causality from any backend
            # batch-shape-dependent kernel selection.
            hidden_states=torch.cat([packed_noisy.flatten(0, 1), packed_source_repeated], dim=1),
            timestep=timesteps[:, None].expand(batch, count).reshape(-1).to(torch.float32) / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=native_image_ids,
            return_dict=False,
        )[0][:, : packed_noisy.shape[2]].reshape_as(packed_noisy)
    finally:
        adapter.attach()
    difference = (native[:, index] - adapted[:, index]).abs().max().item()
    if difference != 0.0:
        raise AssertionError(
            f"s=1 changed native Flux prediction: max_abs={difference}; "
            f"adapter_residual={adapter.residual_statistics()}"
        )
    return difference


def assert_finite_adapter_gradients(adapter: torch.nn.Module) -> None:
    bad = [name for name, parameter in adapter.named_parameters() if parameter.requires_grad and parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
    if bad:
        raise FloatingPointError(f"Non-finite V5 gradients: {', '.join(bad)}")


def main() -> None:
    args = parse_args()
    if args.disable_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    accelerator = Accelerator(mixed_precision="bf16")
    if accelerator.num_processes != 1:
        raise ValueError("One trajectory must stay on one GPU; V5 uses batch vectorization, not cross-GPU communication.")
    torch.manual_seed(args.seed)

    assert_diffusers_revision(TrajectoryAdapterV5Config().diffusers_revision)

    pipeline = FluxKontextPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to(accelerator.device)
    for component in (pipeline.vae, pipeline.text_encoder, pipeline.text_encoder_2, pipeline.transformer):
        component.requires_grad_(False).eval()
    if args.gradient_checkpointing:
        pipeline.transformer.enable_gradient_checkpointing()
    config = TrajectoryAdapterV5Config(
        hidden_size=int(pipeline.transformer.inner_dim),
        pooled_projection_dim=int(pipeline.transformer.config.pooled_projection_dim),
    )
    adapter = FluxKontextStrengthSuppressionAdapterV5(pipeline.transformer, config).attach().to(accelerator.device)
    adapter.train()
    optimizer = torch.optim.AdamW(adapter.trainable_parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    dataset = TrajectoryStripDataset(args.dataset_root, image_size=args.resolution, sample_indices=[args.sample_index])
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_trajectory_batch)
    adapter, optimizer, dataloader = accelerator.prepare(adapter, optimizer, dataloader)
    raw_adapter = accelerator.unwrap_model(adapter)
    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "experiment_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
        raw_adapter.save_pretrained(output_dir / "baseline")

    batch = next(iter(dataloader))
    source_pixels = batch["source_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    target_pixels = batch["target_pixel_values"].to(accelerator.device, dtype=pipeline.vae.dtype)
    all_strengths = batch["strengths"].to(accelerator.device, dtype=torch.float32)
    batch_size, all_count = all_strengths.shape
    with torch.no_grad(), accelerator.autocast():
        source_latents = encode_vae(pipeline.vae, source_pixels)
        all_target_latents = encode_vae(pipeline.vae, target_pixels.flatten(0, 1)).reshape(batch_size, all_count, *source_latents.shape[1:])
        prompt_once, pooled_once, text_ids = pipeline.encode_prompt(
            prompt=batch["prompts"], device=accelerator.device, num_images_per_prompt=1, max_sequence_length=512
        )
    latent_height, latent_width = source_latents.shape[-2:]
    packed_source = pack(pipeline, source_latents)
    guidance_once = torch.full(
        (batch_size,), args.guidance_scale, device=accelerator.device, dtype=torch.float32
    )
    image_seq_len = packed_source.shape[1]
    scheduler_sigmas, scheduler_timesteps = configure_flux_schedule(
        pipeline.scheduler, args.num_inference_steps, accelerator.device, image_seq_len
    )

    loss_fn = TrajectoryLossV5(
        progress_weight=config.progress_weight,
        monotonic_weight=config.monotonic_weight,
        uniform_weight=config.uniform_weight,
        structure_weight=config.structure_weight,
        monotonic_margin=config.monotonic_margin,
    )
    for step in range(1, args.max_train_steps + 1):
        indices = choose_strength_indices(all_count, args.train_strength_count, accelerator.device)
        strengths = all_strengths[:, indices]
        target_latents = all_target_latents[:, indices]
        count = strengths.shape[1]
        packed_targets = pack(pipeline, target_latents.flatten(0, 1)).reshape(batch_size, count, -1, source_latents.shape[1] * 4)
        packed_source_repeated = repeat_over_trajectory(packed_source, count)
        prompt_embeds = repeat_over_trajectory(prompt_once, count)
        pooled_prompt_embeds = repeat_over_trajectory(pooled_once, count)
        guidance = repeat_over_trajectory(guidance_once, count)
        target_ids = FluxKontextPipeline._prepare_latent_image_ids(batch_size * count, latent_height // 2, latent_width // 2, accelerator.device, prompt_embeds.dtype)
        source_ids = target_ids.clone()
        source_ids[:, 0] = 1
        image_ids = torch.cat([target_ids, source_ids], dim=0)

        sigma_index = torch.randint(0, len(scheduler_timesteps), (batch_size,), device=accelerator.device)
        sigma = scheduler_sigmas[sigma_index].to(target_latents.dtype)
        timesteps = scheduler_timesteps[sigma_index]
        noise = torch.randn((batch_size, 1, *target_latents.shape[2:]), device=accelerator.device, dtype=target_latents.dtype).expand_as(target_latents)
        target_velocity = noise - target_latents
        noisy = (1.0 - sigma[:, None, None, None, None]) * target_latents + sigma[:, None, None, None, None] * noise
        packed_noisy = pack(pipeline, noisy.flatten(0, 1)).reshape_as(packed_targets)
        packed_velocity = pack(pipeline, target_velocity.flatten(0, 1)).reshape_as(packed_targets)
        # The progress coordinate system is external to the candidate branch:
        # source packed latents define q=0 and this frozen native s=1 x0 defines q=1.
        full_noisy = (
            (1.0 - sigma[:, None, None, None]) * all_target_latents[:, -1]
            + sigma[:, None, None, None] * noise[:, 0]
        )
        packed_full_noisy = pack(pipeline, full_noisy)
        progress_full_reference = native_progress_full_reference(
            raw_adapter, pipeline, packed_full_noisy, packed_source, prompt_once, pooled_once,
            guidance_once, text_ids, image_ids, sigma, timesteps,
        )

        optimizer.zero_grad(set_to_none=True)
        with accelerator.autocast():
            prediction = predict(
                pipeline, packed_noisy, packed_source_repeated, prompt_embeds, pooled_prompt_embeds,
                guidance, text_ids, image_ids, strengths, timesteps, step % args.diagnostic_every == 0,
            )
            losses = loss_fn(
                prediction, packed_velocity, packed_noisy, sigma, packed_targets, packed_source, strengths,
                packed_source, progress_full_reference,
                grid_shape=(latent_height // 2, latent_width // 2),
            )
        if step == 1:
            # This isolates the architectural guarantee from any later update:
            # zero-initialized V5 must be bitwise native before optimization.
            assert_s1_parity(
                raw_adapter, pipeline, packed_noisy, packed_source_repeated, prompt_embeds, pooled_prompt_embeds,
                guidance, text_ids, image_ids, strengths, timesteps,
            )
        accelerator.backward(losses.loss)
        assert_finite_adapter_gradients(raw_adapter)
        accelerator.clip_grad_norm_(raw_adapter.parameters(), 1.0)
        optimizer.step()

        if accelerator.is_main_process and (step == 1 or step % 10 == 0):
            print(
                f"step={step} loss={losses.loss.item():.6f} flow={losses.flow_loss.item():.6f} "
                f"progress={losses.progress_loss.item():.6f} monotonic={losses.monotonic_loss.item():.6f} "
                f"uniform={losses.uniform_loss.item():.6f} structure={losses.structure_loss.item():.6f}",
                flush=True,
            )
        if accelerator.is_main_process and step % args.diagnostic_every == 0:
            parity = assert_s1_parity(
                raw_adapter, pipeline, packed_noisy, packed_source_repeated, prompt_embeds, pooled_prompt_embeds,
                guidance, text_ids, image_ids, strengths, timesteps,
            )
            # ``assert_s1_parity`` temporarily detaches and reattaches the
            # wrappers.  Record a fresh branch-local pass afterwards so the
            # residual diagnostic belongs to the active wrappers.
            with torch.no_grad():
                predict(
                    pipeline, packed_noisy, packed_source_repeated, prompt_embeds, pooled_prompt_embeds,
                    guidance, text_ids, image_ids, strengths, timesteps, record_diagnostics=True,
                )
            metrics = {
                "step": step,
                "strengths": strengths[0].detach().cpu().tolist(),
                "flow_loss": losses.flow_loss.item(),
                "progress_loss": losses.progress_loss.item(),
                "monotonic_loss": losses.monotonic_loss.item(),
                "uniform_loss": losses.uniform_loss.item(),
                "structure_loss": losses.structure_loss.item(),
                "progress_proxy": losses.progress[0].cpu().tolist(),
                "progress_reference_valid": bool(losses.progress_valid_mask[0].item()),
                "velocities_proxy": losses.velocities[0].cpu().tolist(),
                "structure_source_drift": losses.structure_source_drift[0].cpu().tolist(),
                "monotonic_violations": int(losses.monotonic_violations.sum().item()),
                "adapter_residual": raw_adapter.residual_statistics(),
                "s1_native_max_abs": parity,
            }
            (output_dir / f"diagnostics_step_{step:04d}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if accelerator.is_main_process and step % args.checkpoint_every == 0:
            raw_adapter.save_pretrained(output_dir / f"checkpoint-{step}")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        raw_adapter.save_pretrained(output_dir / "final")


if __name__ == "__main__":
    main()
