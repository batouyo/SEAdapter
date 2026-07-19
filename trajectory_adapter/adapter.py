from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

from .attention_processor import TrajectoryFluxAttnProcessor, TrajectoryPassthroughFluxAttnProcessor
from .config import TrajectoryAdapterConfig


class FluxKontextTrajectoryAdapter(torch.nn.Module):
    def __init__(self, transformer, config: TrajectoryAdapterConfig | None = None) -> None:
        super().__init__()
        hidden_size = int(transformer.inner_dim)
        config = config or TrajectoryAdapterConfig(hidden_size=hidden_size)
        if config.hidden_size != hidden_size:
            raise ValueError(f"Adapter hidden_size={config.hidden_size} does not match Flux hidden_size={hidden_size}.")
        self.config = config
        self.processors = torch.nn.ModuleDict()
        # Keep the frozen backbone outside this module's state_dict. The same trainable processors
        # are registered both here and on the selected Flux attention modules while attached.
        object.__setattr__(self, "_transformer", transformer)
        self._original_processors: dict[str, object] = {}
        self._attached = False

        dual_block_count = len(transformer.transformer_blocks)
        for index in config.strength_dual_block_indices:
            if not 0 <= index < dual_block_count:
                raise ValueError(f"strength dual block index {index} is outside [0, {dual_block_count - 1}].")
            self.processors[f"dual_{index}"] = TrajectoryFluxAttnProcessor(
                source_attention=transformer.transformer_blocks[index].attn,
                adapter_dim=config.adapter_dim,
                num_fourier_frequencies=config.num_fourier_frequencies,
                enable_cross_strength=(config.enable_cross_strength and index in config.cross_dual_block_indices),
                cross_lora_rank=config.cross_lora_rank,
                cross_alpha_max=config.cross_alpha_max,
            )

    def attach(self) -> "FluxKontextTrajectoryAdapter":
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
                    raise ValueError(
                        f"{key} uses {block.attn.processor.__class__.__name__}; attach requires the default FluxAttnProcessor."
                    )
                self._original_processors[key] = block.attn.processor
                processor = self.processors[key] if key in self.processors else TrajectoryPassthroughFluxAttnProcessor()
                block.attn.set_processor(processor)
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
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
        # The copied Flux Q/K/V/O weights are frozen reconstruction data: they
        # are recreated from the requested base model at load time. Saving them
        # would both bloat the checkpoint and conceal a base-model mismatch.
        state_dict = {
            name: parameter.detach().cpu().contiguous()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        save_file(state_dict, str(output_dir / "adapter_model.safetensors"))

    @classmethod
    def from_pretrained(cls, transformer, adapter_dir: str | Path) -> "FluxKontextTrajectoryAdapter":
        adapter_dir = Path(adapter_dir)
        with (adapter_dir / "adapter_config.json").open("r", encoding="utf-8") as handle:
            config = TrajectoryAdapterConfig.from_dict(json.load(handle))
        adapter = cls(transformer=transformer, config=config)
        saved_state = load_file(str(adapter_dir / "adapter_model.safetensors"))
        incompatible = adapter.load_state_dict(saved_state, strict=False)
        trainable_names = {name for name, parameter in adapter.named_parameters() if parameter.requires_grad}
        missing_trainable = trainable_names.intersection(incompatible.missing_keys)
        if missing_trainable or incompatible.unexpected_keys:
            raise ValueError(
                "Adapter checkpoint does not match its V2 configuration. "
                f"Missing trainable tensors={sorted(missing_trainable)}, "
                f"unexpected tensors={sorted(incompatible.unexpected_keys)}."
            )
        return adapter
