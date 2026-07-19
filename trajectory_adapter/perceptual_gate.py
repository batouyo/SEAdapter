from __future__ import annotations

import torch
import torch.nn.functional as functional


class VaeTokenPerceptualGate:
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
        latent_height = 2 * (int(image_height) // (vae_scale_factor * 2))
        latent_width = 2 * (int(image_width) // (vae_scale_factor * 2))
        expected_tokens = (latent_height // 2) * (latent_width // 2)
        if token_count != expected_tokens:
            raise ValueError(
                f"Packed token count {token_count} does not match image size {image_size}; expected {expected_tokens}."
            )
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
        latents = latents.permute(0, 3, 1, 4, 2, 5).contiguous()
        return latents.view(batch_size, packed_channels // 4, latent_height, latent_width)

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
            raise ValueError(
                f"Current and source packed latents must match, got {current_tokens.shape} and {source_tokens.shape}."
            )
        current = self._unpack_tokens(current_tokens, image_size, vae_scale_factor)
        source = self._unpack_tokens(source_tokens, image_size, vae_scale_factor)
        scaling_factor = float(vae.config.scaling_factor)
        shift_factor = float(vae.config.shift_factor)
        current = current / scaling_factor + shift_factor
        source = source / scaling_factor + shift_factor
        parameter = next(vae.decoder.parameters())
        current = current.to(device=parameter.device, dtype=parameter.dtype)
        source = source.to(device=parameter.device, dtype=parameter.dtype)

        current_features = self._decoder_features(vae, current)
        source_features = self._decoder_features(vae, source)
        target_size = current.shape[-2:]
        differences = []
        for current_feature, source_feature in zip(current_features, source_features):
            current_feature = functional.normalize(current_feature, dim=1)
            source_feature = functional.normalize(source_feature, dim=1)
            difference = (current_feature - source_feature).square().sum(dim=1, keepdim=True)
            if difference.shape[-2:] != target_size:
                difference = functional.interpolate(
                    difference, size=target_size, mode="bilinear", align_corners=False
                )
            differences.append(difference)
        score_map = torch.stack(differences).mean(dim=0)
        score_map = functional.avg_pool2d(score_map, kernel_size=2, stride=2)
        return score_map.flatten(start_dim=1)

    def to_soft_mask(self, token_scores: torch.Tensor) -> torch.Tensor:
        if token_scores.ndim != 2:
            raise ValueError("token_scores must have shape [B, N].")
        mask = torch.sigmoid((token_scores - self.threshold) / self.temperature)
        if self.smoothing_kernel == 1:
            return mask
        token_count = mask.shape[-1]
        token_height = int(token_count**0.5)
        if token_height * token_height != token_count:
            raise ValueError("Gate smoothing currently requires a square token grid.")
        mask_2d = mask.view(mask.shape[0], 1, token_height, token_height)
        padding = self.smoothing_kernel // 2
        mask_2d = functional.avg_pool2d(
            mask_2d, kernel_size=self.smoothing_kernel, stride=1, padding=padding
        )
        return mask_2d.flatten(start_dim=1)

    def trajectory_mask_from_scores(self, per_strength_scores: torch.Tensor) -> torch.Tensor:
        """Turn [B, K, N] perceptual differences into one shared trajectory Gate.

        A token belongs to the editable support if any strength changes it.  The
        shared support makes routing stable when an edit starts weakly at low
        strength and becomes visible only at high strength.
        """
        if per_strength_scores.ndim != 3:
            raise ValueError("per_strength_scores must have shape [B, K, N].")
        return self.to_soft_mask(per_strength_scores.amax(dim=1))

    @torch.no_grad()
    def trajectory_mask(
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
        return self.trajectory_mask_from_scores(scores)

    @torch.no_grad()
    def training_mask(
        self,
        vae,
        source_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        image_size: tuple[int, int],
        vae_scale_factor: int,
    ) -> torch.Tensor:
        if target_tokens.ndim != 4:
            raise ValueError("target_tokens must have shape [B, K, N, C].")
        return self.trajectory_mask(
            vae,
            source_tokens,
            target_tokens,
            image_size,
            vae_scale_factor,
        )

    @torch.no_grad()
    def inference_mask(
        self,
        vae,
        x0_trajectory_tokens: torch.Tensor,
        source_tokens: torch.Tensor,
        image_size: tuple[int, int],
        vae_scale_factor: int,
    ) -> torch.Tensor:
        return self.trajectory_mask(
            vae,
            source_tokens,
            x0_trajectory_tokens,
            image_size,
            vae_scale_factor,
        )
