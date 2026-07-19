from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

from .config import TrajectoryAdapterV3Config
from .cross_strength_attention import DirectCrossStrengthAttention
from .dual_block import TrajectoryFluxDualBlockV3, TrajectoryPassthroughFluxAttnProcessor
from .strength_modulation import FourierStrengthEncoder, TargetStrengthModulation


class FluxKontextTrajectoryAdapterV3(torch.nn.Module):
    """Lifecycle owner for V3 modules; the Flux backbone is never checkpointed here."""

    def __init__(self, transformer, config: TrajectoryAdapterV3Config | None = None) -> None:
        super().__init__()
        hidden_size = int(transformer.inner_dim)
        config = config or TrajectoryAdapterV3Config(hidden_size=hidden_size)
        if config.hidden_size != hidden_size:
            raise ValueError(f"Adapter hidden_size={config.hidden_size} does not match Flux hidden_size={hidden_size}.")
        self.config = config
        self.strength_encoder = FourierStrengthEncoder(config.adapter_dim, config.num_fourier_frequencies)
        self.modulations = torch.nn.ModuleDict()
        self.cross_attentions = torch.nn.ModuleDict()
        object.__setattr__(self, "_transformer", transformer)
        object.__setattr__(self, "_original_blocks", {})
        object.__setattr__(self, "_active_wrappers", {})
        self._original_processors: dict[str, object] = {}
        self._attached = False

        dual_block_count = len(transformer.transformer_blocks)
        for index in config.strength_dual_block_indices:
            if not 0 <= index < dual_block_count:
                raise ValueError(f"dual block index {index} is outside [0, {dual_block_count - 1}].")
            if config.enable_strength_modulation:
                self.modulations[f"dual_{index}"] = TargetStrengthModulation(
                    config.adapter_dim, hidden_size, config.modulation_limit
                )
        if config.enable_cross_strength:
            for index in config.cross_dual_block_indices:
                self.cross_attentions[f"dual_{index}"] = DirectCrossStrengthAttention(
                    transformer.transformer_blocks[index].attn, config.adapter_dim
                )

    def attach(self) -> "FluxKontextTrajectoryAdapterV3":
        if self._attached:
            return self
        self._transformer.requires_grad_(False)
        for stream_name, blocks in (
            ("dual", self._transformer.transformer_blocks),
            ("single", self._transformer.single_transformer_blocks),
        ):
            for index, block in enumerate(blocks):
                key = f"{stream_name}_{index}"
                if not isinstance(block.attn.processor, FluxAttnProcessor):
                    raise ValueError(f"{key} must use FluxAttnProcessor before V3 attach.")
                self._original_processors[key] = block.attn.processor
                block.attn.set_processor(TrajectoryPassthroughFluxAttnProcessor())

        selected_indices = set()
        if self.config.enable_strength_modulation:
            selected_indices.update(self.config.strength_dual_block_indices)
        if self.config.enable_cross_strength:
            selected_indices.update(self.config.cross_dual_block_indices)
        for index in sorted(selected_indices):
            original = self._transformer.transformer_blocks[index]
            key = f"dual_{index}"
            wrapper = TrajectoryFluxDualBlockV3(
                original,
                self.strength_encoder,
                self.modulations[key] if key in self.modulations else None,
                self.cross_attentions[key] if key in self.cross_attentions else None,
            )
            self._original_blocks[index] = original
            self._active_wrappers[index] = wrapper
            self._transformer.transformer_blocks[index] = wrapper
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
        for index, original in self._original_blocks.items():
            self._transformer.transformer_blocks[index] = original
        self._original_blocks.clear()
        self._active_wrappers.clear()
        for stream_name, blocks in (
            ("dual", self._transformer.transformer_blocks),
            ("single", self._transformer.single_transformer_blocks),
        ):
            for index, block in enumerate(blocks):
                block.attn.set_processor(self._original_processors[f"{stream_name}_{index}"])
        self._original_processors.clear()
        self._attached = False

    def trainable_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def save_pretrained(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "adapter_config.json").open("w", encoding="utf-8") as handle:
            json.dump(self.config.to_dict(), handle, indent=2)
        state_dict = {
            name: parameter.detach().cpu().contiguous()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        save_file(state_dict, str(output_dir / "adapter_model.safetensors"))

    def load_matching_weights(self, adapter_dir: str | Path) -> None:
        """Load shared V3 weights while leaving newly enabled Cross modules at zero initialization."""

        adapter_dir = Path(adapter_dir)
        with (adapter_dir / "adapter_config.json").open("r", encoding="utf-8") as handle:
            source_config = TrajectoryAdapterV3Config.from_dict(json.load(handle))
        for name in (
            "strengths",
            "hidden_size",
            "adapter_dim",
            "num_fourier_frequencies",
            "strength_dual_block_indices",
            "modulation_limit",
        ):
            if getattr(source_config, name) != getattr(self.config, name):
                raise ValueError(f"Cannot initialize V3 from a checkpoint with different {name}.")
        saved_state = load_file(str(adapter_dir / "adapter_model.safetensors"))
        incompatible = self.load_state_dict(saved_state, strict=False)
        invalid_missing = [name for name in incompatible.missing_keys if not name.startswith("cross_attentions.")]
        if invalid_missing or incompatible.unexpected_keys:
            raise ValueError(
                "V3 initialization checkpoint does not match shared modules. "
                f"Missing tensors={invalid_missing}, unexpected tensors={sorted(incompatible.unexpected_keys)}."
            )

    @classmethod
    def from_pretrained(cls, transformer, adapter_dir: str | Path) -> "FluxKontextTrajectoryAdapterV3":
        adapter_dir = Path(adapter_dir)
        with (adapter_dir / "adapter_config.json").open("r", encoding="utf-8") as handle:
            config = TrajectoryAdapterV3Config.from_dict(json.load(handle))
        adapter = cls(transformer=transformer, config=config)
        saved_state = load_file(str(adapter_dir / "adapter_model.safetensors"))
        incompatible = adapter.load_state_dict(saved_state, strict=False)
        trainable_names = {name for name, parameter in adapter.named_parameters() if parameter.requires_grad}
        missing_trainable = trainable_names.intersection(incompatible.missing_keys)
        if missing_trainable or incompatible.unexpected_keys:
            raise ValueError(
                "V3 adapter checkpoint does not match its configuration. "
                f"Missing trainable tensors={sorted(missing_trainable)}, "
                f"unexpected tensors={sorted(incompatible.unexpected_keys)}."
            )
        return adapter
