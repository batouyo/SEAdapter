from __future__ import annotations

import torch
import torch.nn.functional as functional


class VaeTokenPerStrengthGate:
    """Non-trainable, per-strength edit activation from VAE decoder features."""

    def __init__(self, threshold: float = 0.2, temperature: float = 0.05, smoothing_kernel: int = 3) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if smoothing_kernel < 1 or smoothing_kernel % 2 == 0:
            raise ValueError("smoothing_kernel must be a positive odd integer.")
        self.threshold = threshold
        self.temperature = temperature
        self.smoothing_kernel = smoothing_kernel

    @staticmethod
    def _unpack_tokens(
        packed_latents: torch.Tensor,
        image_size: tuple[int, int],
        vae_scale_factor: int,
    ) -> torch.Tensor:
        batch_size, token_count, packed_channels = packed_latents.shape
        image_height, image_width = image_size
        latent_height = 2 * (image_height // (vae_scale_factor * 2))
        latent_width = 2 * (image_width // (vae_scale_factor * 2))
        expected_tokens = (latent_height // 2) * (latent_width // 2)
        if token_count != expected_tokens:
            raise ValueError(f"Packed token count {token_count} does not match image size {image_size}.")
        if packed_channels % 4 != 0:
            raise ValueError("Packed Flux latent channels must be divisible by four.")
        latents = packed_latents.view(
            batch_size,
            latent_height // 2,
            latent_width // 2,
            packed_channels // 4,
            2,
            2,
        )
        return latents.permute(0, 3, 1, 4, 2, 5).contiguous().view(
            batch_size, packed_channels // 4, latent_height, latent_width
        )

    @staticmethod
    def _decoder_features(vae, latents: torch.Tensor) -> tuple[torch.Tensor, ...]:
        decoder = vae.decoder
        hidden_states = decoder.conv_in(latents)
        conv_in = hidden_states
        hidden_states = decoder.mid_block(hidden_states)
        mid_block = hidden_states
        hidden_states = decoder.up_blocks[0](hidden_states)
        return conv_in, mid_block, hidden_states

    @torch.no_grad()
    def token_scores(
        self,
        vae,
        current_tokens: torch.Tensor,
        source_tokens: torch.Tensor,
        image_size: tuple[int, int],
        vae_scale_factor: int,
    ) -> torch.Tensor:
        if current_tokens.shape != source_tokens.shape:
            raise ValueError("Current and source packed latents must have identical shapes.")
        current = self._unpack_tokens(current_tokens, image_size, vae_scale_factor)
        source = self._unpack_tokens(source_tokens, image_size, vae_scale_factor)
        current = current / float(vae.config.scaling_factor) + float(vae.config.shift_factor)
        source = source / float(vae.config.scaling_factor) + float(vae.config.shift_factor)
        parameter = next(vae.decoder.parameters())
        current = current.to(device=parameter.device, dtype=parameter.dtype)
        source = source.to(device=parameter.device, dtype=parameter.dtype)
        current_features = self._decoder_features(vae, current)
        source_features = self._decoder_features(vae, source)
        differences = []
        for current_feature, source_feature in zip(current_features, source_features):
            current_feature = functional.normalize(current_feature, dim=1)
            source_feature = functional.normalize(source_feature, dim=1)
            difference = (current_feature - source_feature).square().sum(dim=1, keepdim=True)
            if difference.shape[-2:] != current.shape[-2:]:
                difference = functional.interpolate(difference, size=current.shape[-2:], mode="bilinear", align_corners=False)
            differences.append(difference)
        score_map = torch.stack(differences).mean(dim=0)
        return functional.avg_pool2d(score_map, kernel_size=2, stride=2).flatten(start_dim=1)

    def activation_from_scores(self, per_strength_scores: torch.Tensor) -> torch.Tensor:
        if per_strength_scores.ndim != 3:
            raise ValueError("per_strength_scores must have shape [B, K, N].")
        batch_size, trajectory_length, token_count = per_strength_scores.shape
        activation = torch.sigmoid((per_strength_scores - self.threshold) / self.temperature)
        if self.smoothing_kernel > 1:
            side = int(token_count**0.5)
            if side * side != token_count:
                raise ValueError("Gate smoothing requires a square token grid.")
            activation = functional.avg_pool2d(
                activation.reshape(batch_size * trajectory_length, 1, side, side),
                kernel_size=self.smoothing_kernel,
                stride=1,
                padding=self.smoothing_kernel // 2,
            ).flatten(start_dim=1).reshape(batch_size, trajectory_length, token_count)
        return activation

    @torch.no_grad()
    def activation(
        self,
        vae,
        source_tokens: torch.Tensor,
        trajectory_tokens: torch.Tensor,
        image_size: tuple[int, int],
        vae_scale_factor: int,
    ) -> torch.Tensor:
        if trajectory_tokens.ndim != 4:
            raise ValueError("trajectory_tokens must have shape [B, K, N, C].")
        batch_size, trajectory_length, token_count, channels = trajectory_tokens.shape
        if source_tokens.shape != (batch_size, token_count, channels):
            raise ValueError("source_tokens must have shape [B, N, C] matching trajectory_tokens.")
        repeated_source = source_tokens[:, None].expand(batch_size, trajectory_length, token_count, channels)
        scores = self.token_scores(
            vae,
            trajectory_tokens.reshape(batch_size * trajectory_length, token_count, channels),
            repeated_source.reshape(batch_size * trajectory_length, token_count, channels),
            image_size,
            vae_scale_factor,
        ).reshape(batch_size, trajectory_length, token_count)
        return self.activation_from_scores(scores)

    @staticmethod
    def support(edit_activation: torch.Tensor) -> torch.Tensor:
        if edit_activation.ndim != 3:
            raise ValueError("edit_activation must have shape [B, K, N].")
        return edit_activation.amax(dim=1)
