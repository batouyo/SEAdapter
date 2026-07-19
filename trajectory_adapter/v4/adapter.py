from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

from ..v3.config import TrajectoryAdapterV3Config
from ..v3.strength_modulation import FourierStrengthEncoder, TargetStrengthModulation
from .config import TrajectoryAdapterV4Config
from .cross_strength_attention import EndpointAnchoredCrossStrengthAttention
from .dual_block import TrajectoryFluxDualBlockV4, TrajectoryPassthroughFluxAttnProcessorV4


class FluxKontextTrajectoryAdapterV4(torch.nn.Module):
    """V4 lifecycle owner. It checkpoints adapters only and never the Flux backbone."""

    def __init__(self, transformer, config: TrajectoryAdapterV4Config | None = None) -> None:
        super().__init__()
        hidden_size = int(transformer.inner_dim)
        self.config = config or TrajectoryAdapterV4Config(hidden_size=hidden_size)
        if self.config.hidden_size != hidden_size:
            raise ValueError("Adapter hidden size does not match Flux.")
        self.strength_encoder = FourierStrengthEncoder(self.config.adapter_dim, self.config.num_fourier_frequencies)
        self.modulations = torch.nn.ModuleDict()
        self.cross_attentions = torch.nn.ModuleDict()
        object.__setattr__(self, "_transformer", transformer)
        object.__setattr__(self, "_original_blocks", {})
        object.__setattr__(self, "_active_wrappers", {})
        self._original_processors: dict[str, object] = {}
        self._attached = False
        for index in self.config.strength_dual_block_indices:
            if not 0 <= index < len(transformer.transformer_blocks):
                raise ValueError(f"dual block {index} is out of range.")
            if self.config.enable_strength_modulation:
                self.modulations[f"dual_{index}"] = TargetStrengthModulation(self.config.adapter_dim, hidden_size, self.config.modulation_limit)
        if self.config.enable_cross_strength:
            for index in self.config.cross_dual_block_indices:
                self.cross_attentions[f"dual_{index}"] = EndpointAnchoredCrossStrengthAttention(
                    transformer.transformer_blocks[index].attn,
                    self.config.adapter_dim,
                    self.config.cross_start_sigma,
                    self.config.cross_time_exponent,
                )

    def attach(self):
        if self._attached:
            return self
        self._transformer.requires_grad_(False)
        for stream_name, blocks in (("dual", self._transformer.transformer_blocks), ("single", self._transformer.single_transformer_blocks)):
            for index, block in enumerate(blocks):
                key = f"{stream_name}_{index}"
                if not isinstance(block.attn.processor, FluxAttnProcessor):
                    raise ValueError(f"{key} must use FluxAttnProcessor before V4 attach.")
                self._original_processors[key] = block.attn.processor
                block.attn.set_processor(TrajectoryPassthroughFluxAttnProcessorV4())
        selected = set(self.config.strength_dual_block_indices if self.config.enable_strength_modulation else ())
        selected.update(self.config.cross_dual_block_indices if self.config.enable_cross_strength else ())
        for index in sorted(selected):
            original = self._transformer.transformer_blocks[index]
            key = f"dual_{index}"
            wrapper = TrajectoryFluxDualBlockV4(
                original, self.strength_encoder, self.modulations[key] if key in self.modulations else None,
                self.cross_attentions[key] if key in self.cross_attentions else None, self.config.cross_max_native_ratio,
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
        for stream_name, blocks in (("dual", self._transformer.transformer_blocks), ("single", self._transformer.single_transformer_blocks)):
            for index, block in enumerate(blocks):
                block.attn.set_processor(self._original_processors[f"{stream_name}_{index}"])
        self._original_processors.clear()
        self._attached = False

    def set_training_stage(self, stage: str) -> None:
        if stage not in {"strength", "cross"}:
            raise ValueError("stage must be 'strength' or 'cross'.")
        strength_trainable = stage == "strength"
        cross_trainable = stage == "cross"
        for module in (self.strength_encoder, self.modulations):
            module.requires_grad_(strength_trainable)
        self.cross_attentions.requires_grad_(cross_trainable)

    def trainable_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def load_strength_from_v3(self, adapter_dir: str | Path) -> None:
        adapter_dir = Path(adapter_dir)
        source_config = TrajectoryAdapterV3Config.from_dict(json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8")))
        for name in ("strengths", "hidden_size", "adapter_dim", "num_fourier_frequencies", "strength_dual_block_indices", "modulation_limit"):
            if getattr(source_config, name) != getattr(self.config, name):
                raise ValueError(f"V3 Strength checkpoint differs in {name}.")
        state = load_file(str(adapter_dir / "adapter_model.safetensors"))
        strength_state = {name: value for name, value in state.items() if name == "strength_encoder" or name.startswith("strength_encoder.") or name.startswith("modulations.")}
        incompatible = self.load_state_dict(strength_state, strict=False)
        invalid = [name for name in incompatible.missing_keys if not name.startswith("cross_attentions.")]
        if invalid or incompatible.unexpected_keys:
            raise ValueError(f"Cannot load V3 Strength weights: missing={invalid}, unexpected={incompatible.unexpected_keys}.")

    def load_strength_from_v4(self, adapter_dir: str | Path) -> None:
        adapter_dir = Path(adapter_dir)
        source_config = TrajectoryAdapterV4Config.from_dict(json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8")))
        for name in ("strengths", "hidden_size", "adapter_dim", "num_fourier_frequencies", "strength_dual_block_indices", "modulation_limit"):
            if getattr(source_config, name) != getattr(self.config, name):
                raise ValueError(f"V4 Strength checkpoint differs in {name}.")
        state = load_file(str(adapter_dir / "adapter_model.safetensors"))
        strength_state = {name: value for name, value in state.items() if name == "strength_encoder" or name.startswith("strength_encoder.") or name.startswith("modulations.")}
        incompatible = self.load_state_dict(strength_state, strict=False)
        invalid = [name for name in incompatible.missing_keys if not name.startswith("cross_attentions.")]
        if invalid or incompatible.unexpected_keys:
            raise ValueError(f"Cannot load V4 Strength weights: missing={invalid}, unexpected={incompatible.unexpected_keys}.")

    def load_strength_checkpoint(self, adapter_dir: str | Path) -> None:
        adapter_dir = Path(adapter_dir)
        values = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        version = values.get("architecture_version")
        if version == 3:
            self.load_strength_from_v3(adapter_dir)
        elif version == 4:
            self.load_strength_from_v4(adapter_dir)
        else:
            raise ValueError("Strength initialization requires a V3 or V4 adapter checkpoint.")

    def save_pretrained(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "adapter_config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        state = {name: value.detach().cpu().contiguous() for name, value in self.named_parameters()}
        save_file(state, str(output_dir / "adapter_model.safetensors"))

    @classmethod
    def from_pretrained(cls, transformer, adapter_dir: str | Path):
        adapter_dir = Path(adapter_dir)
        config = TrajectoryAdapterV4Config.from_dict(json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8")))
        adapter = cls(transformer, config)
        incompatible = adapter.load_state_dict(load_file(str(adapter_dir / "adapter_model.safetensors")), strict=False)
        trainable = {name for name, _ in adapter.named_parameters()}
        missing = trainable.intersection(incompatible.missing_keys)
        if missing or incompatible.unexpected_keys:
            raise ValueError(f"Invalid V4 checkpoint: missing={sorted(missing)}, unexpected={sorted(incompatible.unexpected_keys)}.")
        return adapter
