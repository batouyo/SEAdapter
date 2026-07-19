from __future__ import annotations

import math

import torch


def adapter_gradient_statistics(adapter: torch.nn.Module) -> dict[str, object]:
    groups: dict[str, torch.nn.Module] = {"strength_encoder": adapter.strength_encoder}
    groups.update({name: module for name, module in adapter.modulations.items()})
    groups.update({name: module for name, module in adapter.cross_attentions.items()})
    squared_norms = {}
    for name, module in groups.items():
        squared_norms[name] = sum(
            parameter.grad.detach().float().square().sum().item()
            for parameter in module.parameters()
            if parameter.grad is not None
        )
    total = sum(squared_norms.values())
    if total == 0.0:
        return {"total_norm": 0.0, "top_group": None, "top_share": 0.0, "effective_group_count": 0.0, "per_group_norm": squared_norms}
    shares = {name: value / total for name, value in squared_norms.items()}
    top_group = max(shares, key=shares.get)
    entropy = -sum(share * math.log(share) for share in shares.values() if share > 0.0)
    return {
        "total_norm": math.sqrt(total),
        "top_group": top_group,
        "top_share": shares[top_group],
        "effective_group_count": math.exp(entropy),
        "per_group_norm": {name: math.sqrt(value) for name, value in squared_norms.items()},
    }


def adapter_residual_statistics(adapter: torch.nn.Module) -> dict[str, object]:
    records = [wrapper.last_diagnostics for wrapper in adapter._active_wrappers.values() if wrapper.last_diagnostics]
    if not records:
        return {"wrapper_count": 0}
    result: dict[str, object] = {"wrapper_count": len(records)}
    for name in records[0]:
        result[name] = torch.tensor([record[name] for record in records]).mean(dim=0).tolist()
    native = torch.tensor(result["native_attention_rms_per_strength"])
    cross = torch.tensor(result["cross_attention_rms_per_strength"])
    result["cross_to_native_attention_ratio_per_strength"] = (cross / native.clamp_min(1e-12)).tolist()
    return result


def per_strength_gate_statistics(edit_activation: torch.Tensor) -> dict[str, object]:
    support = edit_activation.amax(dim=1)
    return {
        "per_strength_mean": edit_activation.float().mean(dim=(0, 2)).cpu().tolist(),
        "per_strength_coverage_gt_0_5": (edit_activation > 0.5).float().mean(dim=(0, 2)).cpu().tolist(),
        "support_mean": support.float().mean().item(),
        "support_coverage_gt_0_5": (support > 0.5).float().mean().item(),
    }
