# Flux-Kontext Trajectory Adapter

Research implementation of a seven-branch edit-strength trajectory adapter for FLUX.1-Kontext-dev.

The fixed internal strength grid is `0, 1/6, 2/6, 3/6, 4/6, 5/6, 1`. All seven branches share the same source image, prompt, diffusion timestep, and initial noise.

V2 keeps native Flux attention intact. Independent strength residuals are added only to target-image tokens in dual blocks `[4, 9, 14, 18]`. In dual blocks `[9, 14, 18]`, a parallel trajectory branch copies the layer's image-side Q/K/V/QK-norm/output projections, freezes those copied weights, and trains only LoRA, strength conditions, relative-strength bias, and a small zero-initialized scale. It communicates only among the seven strengths at the same spatial position. Its output is `Attn_cross - Attn_self`, so matching branch features produce exactly zero Cross-Strength residual.

The base Flux model, VAE, and text encoders stay frozen. Checkpoints contain only `adapter_config.json` and `adapter_model.safetensors`.

## V3: Flux-native strength control

V3 lives beside V2 under `trajectory_adapter/v3/`; it does not load V2 checkpoints. It replaces the free target-token residual with target-only deltas to Flux's native `gate_msa`, `shift_mlp`, `scale_mlp`, and `gate_mlp`. The Cross branch is a fully trainable copy of image Q/K/V and QK-norm with a new zero-initialized output projection. It adds direct same-position cross-strength attention, rather than `Attn_cross - Attn_self`.

V3 uses a per-strength soft Gate `[B, K, N]`. Tokens that remain unchanged exchange information globally across strengths; tokens edited in both branches exchange only with adjacent strengths. `s=1` is still hard-anchored by multiplying every V3 strength and Cross update by `(1-s)`.

Run the causal Strength-only and Cross-only controls separately before combining them:

```bash
PYTHONPATH=. python train_overfit_v3.py --sample_index 7 --resolution 512 \
  --no-enable_cross_strength --output_dir ./outputs/v3_strength_only

PYTHONPATH=. python train_overfit_v3.py --sample_index 7 --resolution 512 \
  --no-enable_strength_modulation --output_dir ./outputs/v3_cross_only
```

For a H20 server whose CUDA ordinal order differs from `nvidia-smi`, bind jobs by GPU UUID rather than display index. The V3 smoke checkpoint is larger because it saves the full trainable Cross Q/K/V weights.

```bash
PYTHONPATH=. python infer_trajectory_v3.py \
  --adapter_path ./outputs/v3_strength_only/final \
  --image /path/to/source.png --prompt "Blur out the shadows around the sand dunes"
```

## Overfit one trajectory

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 train_overfit.py \
  --model_path /data15/hyp/weight/FLUX.1-Kontext-dev \
  --dataset_root /data15/hyp/dataset/continuous_kontext_sample_hf \
  --sample_index 8 \
  --resolution 512 \
  --output_dir ./outputs/overfit_sample_8
```

The default run uses bf16, gradient checkpointing, AdamW at `1e-4`, 2,000 steps, a fixed validation probe every 25 steps, and an adapter checkpoint every 250 steps. On H20, the script disables the failing cuDNN MHA graph backend while retaining mathematically identical SDPA; without gradient checkpointing, the seven-branch 512×512 workload exceeds 95 GB. Each probe records per-strength Flow/x0/image errors, `s=1` native parity, trajectory-level Gate coverage, residual-to-backbone ratios, and gradient concentration. Validation sheets show the seven predicted `x0` frames above their seven ground-truth frames.

For causal ablations, `--no-enable_cross_strength` removes only Cross-Strength Attention. The loss permanently excludes the invalid `(5/6, 1)` delta pair because `s=1` is frozen; V2 starts with `--delta_loss_weight 0` so Cross can be evaluated without a second trajectory constraint.

## Find a local-edit Gate sample

```bash
CUDA_VISIBLE_DEVICES=0 python audit_gate_dataset.py --resolution 256 --max_samples 64 \
  --output_path ./outputs/gate_audit.json
```

The audit ranks samples by the teacher Gate's coverage. Use a low-coverage sample for testing the distinction between preservation and edit regions; a nearly full-image Gate cannot validate that behavior.

## Inference

```bash
CUDA_VISIBLE_DEVICES=0 python infer_trajectory.py \
  --model_path /data15/hyp/weight/FLUX.1-Kontext-dev \
  --adapter_path ./outputs/overfit_sample_8/final \
  --image /path/to/source.png \
  --prompt "Add a fiery aura around the gecko"
```

`--image` must be one source image, not the dataset's nine-panel training strip. It is resized to the requested `--width` and `--height` so the source and generated Gate grids stay aligned. The output directory contains seven individual images, a labeled trajectory sheet, and the final soft edit gate.

## Tests

```bash
PYTHONPATH=. python -m pytest -q tests
```

The tests cover exact trajectory grouping, endpoint anchors, zero-initialization parity, Cross-Strength routing, Gate localization, dataset extraction, loss masking, frozen-backbone gradients, and adapter checkpoint round trips.
