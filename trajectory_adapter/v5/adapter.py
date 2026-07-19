from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

from .config import TrajectoryAdapterV5Config
from .dual_block import TrajectoryFluxDualBlockV5, TrajectoryPassthroughFluxAttnProcessorV5
from .strength_modulation import TargetStrengthSuppressionModulation


class FluxKontextStrengthSuppressionAdapterV5(torch.nn.Module):
    """Owns V5 adapters without checkpointing or training the Flux backbone."""

    def __init__(self, transformer, config: TrajectoryAdapterV5Config | None = None) -> None:
        super().__init__()
        hidden_size = int(transformer.inner_dim)
        pooled_dim = int(getattr(transformer.config, "pooled_projection_dim", 768))
        self.config = config or TrajectoryAdapterV5Config(
            hidden_size=hidden_size, pooled_projection_dim=pooled_dim
        )
        if self.config.hidden_size != hidden_size:
            raise ValueError("Adapter hidden size does not match Flux.")
        if self.config.pooled_projection_dim != pooled_dim:
            raise ValueError("Adapter pooled prompt dimension does not match Flux.")
        self.modulations = torch.nn.ModuleDict()
        for index in self.config.strength_dual_block_indices:
            if not 0 <= index < len(transformer.transformer_blocks):
                raise ValueError(f"dual block {index} is out of range.")
            self.modulations[f"dual_{index}"] = TargetStrengthSuppressionModulation(
                adapter_dim=self.config.adapter_dim,
                hidden_size=hidden_size,
                pooled_projection_dim=pooled_dim,
                temb_dim=hidden_size,
                num_scalar_frequencies=self.config.num_scalar_frequencies,
                knot_count=self.config.monotonic_knot_count,
                limit=self.config.modulation_limit,
            )
        object.__setattr__(self, "_transformer", transformer)
        object.__setattr__(self, "_original_blocks", {})
        object.__setattr__(self, "_active_wrappers", {})
        self._original_processors: dict[str, object] = {}
        self._attached = False

    def attach(self):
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
                    raise ValueError(f"{key} must use FluxAttnProcessor before V5 attach.")
                self._original_processors[key] = block.attn.processor
                block.attn.set_processor(TrajectoryPassthroughFluxAttnProcessorV5())
        for index in self.config.strength_dual_block_indices:
            original = self._transformer.transformer_blocks[index]
            key = f"dual_{index}"
            wrapper = TrajectoryFluxDualBlockV5(original, self.modulations[key])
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
        (output_dir / "adapter_config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2), encoding="utf-8"
        )
        state = {name: value.detach().cpu().contiguous() for name, value in self.named_parameters()}
        save_file(state, str(output_dir / "adapter_model.safetensors"))

    @classmethod
    def from_pretrained(cls, transformer, adapter_dir: str | Path):
        adapter_dir = Path(adapter_dir)
        config = TrajectoryAdapterV5Config.from_dict(
            json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        )
        adapter = cls(transformer, config)
        incompatible = adapter.load_state_dict(
            load_file(str(adapter_dir / "adapter_model.safetensors")), strict=False
        )
        expected = {name for name, _ in adapter.named_parameters()}
        missing = expected.intersection(incompatible.missing_keys)
        if missing or incompatible.unexpected_keys:
            raise ValueError(
                f"Invalid V5 checkpoint: missing={sorted(missing)}, unexpected={incompatible.unexpected_keys}."
            )
        return adapter

    def residual_statistics(self) -> dict[str, object]:
        records = [wrapper.last_diagnostics for wrapper in self._active_wrappers.values() if wrapper.last_diagnostics]
        if not records:
            return {"wrapper_count": 0}
        result: dict[str, object] = {"wrapper_count": len(records)}
        for name in records[0]:
            result[name] = torch.tensor([record[name] for record in records]).mean(dim=0).tolist()
        for prefix in ("attention", "ff"):
            native = torch.tensor(result[f"native_{prefix}_rms_per_strength"])
            residual = torch.tensor(result[f"adapter_{prefix}_rms_per_strength"])
            result[f"adapter_to_native_{prefix}_ratio_per_strength"] = (
                residual / native.clamp_min(1e-12)
            ).tolist()
        return result
