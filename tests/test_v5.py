from __future__ import annotations

import pytest
import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor, FluxTransformerBlock

from trajectory_adapter.v5.adapter import FluxKontextStrengthSuppressionAdapterV5
from trajectory_adapter.v5.config import TrajectoryAdapterV5Config
from trajectory_adapter.v5.dual_block import TrajectoryFluxDualBlockV5
from trajectory_adapter.v5.losses import LowFrequencyLatentStructure, TrajectoryLossV5
from trajectory_adapter.v5.pipeline import FluxKontextTrajectoryV5Pipeline
from trajectory_adapter.v5.pipeline_inputs import prepare_strengths_v5
from trajectory_adapter.v5.strength_gate import MonotonicSuppressionGate
from trajectory_adapter.v5.strength_modulation import TargetStrengthSuppressionModulation


def make_modulation(hidden: int = 4) -> TargetStrengthSuppressionModulation:
    return TargetStrengthSuppressionModulation(
        adapter_dim=8, hidden_size=hidden, pooled_projection_dim=3, temb_dim=hidden,
        knot_count=8, limit=1.0,
    )


def conditioning(count: int, hidden: int = 4):
    return torch.randn(count, 3), torch.randn(count, hidden)


def concatenate_deltas(deltas):
    return torch.cat(deltas, dim=-1)


def test_monotonic_gate_has_exact_endpoint_and_ordering_after_randomization():
    gate = MonotonicSuppressionGate(context_dim=6, knot_count=9)
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.normal_()
    context = torch.randn(1, 6).expand(257, -1)
    suppression = torch.linspace(0, 1, 257)
    values = gate(suppression, context)
    assert values[0].item() == 0.0
    assert torch.all(values[1:] >= values[:-1])
    assert values[-1].item() == pytest.approx(1.0)


def test_modulation_is_fixed_direction_times_monotonic_scalar():
    torch.manual_seed(0)
    module = make_modulation()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_()
    strengths = torch.linspace(0, 1, 17)
    pooled_one, temb_one = conditioning(1)
    pooled = pooled_one.expand(len(strengths), -1)
    temb = temb_one.expand(len(strengths), -1)
    output = concatenate_deltas(module(strengths, pooled, temb, flattened_batch=len(strengths)))
    base_context = module.condition_encoder(pooled, temb)
    base_direction = module.output_projection(base_context).tanh().mul(module.limit)
    gate = module.monotonic_gate(1.0 - strengths, base_context)
    assert torch.allclose(output, base_direction * gate[:, None])
    assert torch.allclose(base_direction, base_direction[:1].expand_as(base_direction))
    # Every nonzero branch is collinear with the one fixed residual direction.
    nonzero = gate > 1e-6
    recovered = output[nonzero] / gate[nonzero, None]
    assert torch.allclose(recovered, base_direction[nonzero])


def test_s1_modulation_is_exact_zero_even_after_training_weights_change():
    module = make_modulation()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_()
    pooled, temb = conditioning(3)
    deltas = module(torch.tensor([0.0, 0.5, 1.0]), pooled, temb, flattened_batch=3)
    for delta in deltas:
        assert torch.count_nonzero(delta[-1]) == 0
        assert torch.count_nonzero(delta[0]) > 0


def test_zero_initialized_output_has_finite_nonzero_gradient():
    module = make_modulation()
    pooled, temb = conditioning(3)
    loss = sum(delta.sum() for delta in module(torch.tensor([0.0, 0.5, 1.0]), pooled, temb, 3))
    loss.backward()
    gradient = module.output_projection[-1].weight.grad
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0


class DummyNorm(nn.Module):
    def forward(self, values, emb=None):
        zeros = torch.zeros_like(values[:, 0])
        ones = torch.ones_like(values[:, 0])
        return values, ones, zeros, zeros, ones


class DummyAttention(nn.Module):
    def forward(self, hidden, context, image_rotary_emb=None, **kwargs):
        return hidden, context


class DummyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = DummyNorm()
        self.norm1_context = DummyNorm()
        self.norm2 = nn.Identity()
        self.norm2_context = nn.Identity()
        self.attn = DummyAttention()
        self.ff = nn.Identity()
        self.ff_context = nn.Identity()

    def forward(self, hidden, context, temb, image_rotary_emb=None, joint_attention_kwargs=None):
        hidden = hidden + hidden
        hidden = hidden + hidden
        context = context + context
        context = context + context
        return context, hidden


def test_dual_block_zero_init_matches_native_and_nonzero_writes_target_only():
    base = DummyBlock()
    modulation = make_modulation()
    wrapper = TrajectoryFluxDualBlockV5(base, modulation)
    hidden = torch.randn(2, 4, 4)
    context = torch.randn(2, 3, 4)
    temb = torch.randn(2, 4)
    pooled = torch.randn(2, 3)
    kwargs = {"trajectory_strengths": torch.tensor([0.0, 1.0]), "trajectory_pooled_prompt_embeds": pooled, "trajectory_target_token_count": 2}
    native_context, native_hidden = base(hidden.clone(), context.clone(), temb)
    output_context, output_hidden = wrapper(hidden.clone(), context.clone(), temb, joint_attention_kwargs=kwargs)
    assert torch.equal(output_context, native_context)
    assert torch.equal(output_hidden, native_hidden)
    with torch.no_grad():
        modulation.output_projection[-1].bias.fill_(0.1)
    output_context, output_hidden = wrapper(hidden.clone(), context.clone(), temb, joint_attention_kwargs=kwargs)
    assert torch.equal(output_context, native_context)
    assert torch.equal(output_hidden[:, 2:], native_hidden[:, 2:])
    assert not torch.equal(output_hidden[0, :2], native_hidden[0, :2])
    assert torch.equal(output_hidden[1], native_hidden[1])


def test_real_flux_dual_block_zero_init_matches_native_exactly():
    torch.manual_seed(0)
    base = FluxTransformerBlock(dim=8, num_attention_heads=2, attention_head_dim=4)
    wrapper = TrajectoryFluxDualBlockV5(base, make_modulation(hidden=8))
    hidden = torch.randn(2, 5, 8)
    context = torch.randn(2, 3, 8)
    temb = torch.randn(2, 8)
    pooled = torch.randn(2, 3)
    native_context, native_hidden = base(hidden.clone(), context.clone(), temb)
    wrapped_context, wrapped_hidden = wrapper(
        hidden.clone(), context.clone(), temb,
        joint_attention_kwargs={
            "trajectory_strengths": torch.tensor([0.0, 1.0]),
            "trajectory_pooled_prompt_embeds": pooled,
            "trajectory_target_token_count": 2,
        },
    )
    assert torch.equal(wrapped_context, native_context)
    assert torch.equal(wrapped_hidden, native_hidden)


def test_strength_branches_are_independent_of_group_membership_and_order():
    module = make_modulation()
    with torch.no_grad():
        module.output_projection[-1].bias.fill_(0.1)
    pooled, temb = conditioning(3)
    strengths = torch.tensor([0.2, 0.5, 0.8])
    grouped = concatenate_deltas(module(strengths.unsqueeze(0), pooled, temb, 3))
    single = concatenate_deltas(module(strengths[1:2], pooled[1:2], temb[1:2], 1))
    reordered = concatenate_deltas(module(strengths[[2, 0, 1]].unsqueeze(0), pooled[[2, 0, 1]], temb[[2, 0, 1]], 3))
    assert torch.equal(grouped[1], single[0])
    assert torch.equal(grouped, reordered[[1, 2, 0]])


def test_prepare_strengths_has_unambiguous_scalar_shared_and_per_sample_forms():
    scalar = prepare_strengths_v5(0.3, 3, torch.device("cpu"))
    shared_grid = prepare_strengths_v5([0.2, 0.8], 3, torch.device("cpu"))
    per_sample = prepare_strengths_v5([[0.2], [0.8], [0.4]], 3, torch.device("cpu"))
    assert torch.equal(scalar, torch.full((3, 1), 0.3))
    assert torch.equal(shared_grid, torch.tensor([[0.2, 0.8]]).expand(3, -1))
    assert torch.equal(per_sample, torch.tensor([[0.2], [0.8], [0.4]]))
    # A one-dimensional [B] is intentionally a shared K=B grid, never an
    # implicit per-sample form.
    assert torch.equal(prepare_strengths_v5([0.1, 0.9], 2, torch.device("cpu")), torch.tensor([[0.1, 0.9], [0.1, 0.9]]))
    features = LowFrequencyLatentStructure()(torch.randn(2, 3, 6, 4), grid_shape=(2, 3))
    assert features.shape == (2, 3, 6, 4)


def make_loss_inputs(progress: list[float], strengths: torch.Tensor | None = None, full_reference: float = 1.0):
    values = torch.tensor(progress, dtype=torch.float32).view(1, len(progress), 1, 1)
    zeros = torch.zeros_like(values)
    strengths = strengths if strengths is not None else torch.linspace(0, 1, len(progress)).view(1, -1)
    source = torch.zeros(1, 1, 1)
    full = torch.full((1, 1, 1), full_reference)
    return zeros, zeros, values, values, source, strengths, source, full


def call_loss(loss: TrajectoryLossV5, values):
    prediction, velocity, noisy, target, source, strengths, weak, full = values
    return loss(prediction, velocity, noisy, torch.zeros(1), target, source, strengths, weak, full)


def test_progress_uses_explicit_fixed_references_not_predicted_endpoints():
    features = torch.tensor([[[[0.0]], [[0.5]], [[1.0]]]])
    weak = torch.zeros(1, 1, 1)
    full = torch.ones(1, 1, 1)
    baseline, valid = TrajectoryLossV5.edit_progress(features, weak, full)
    shifted = features.clone()
    shifted[:, 0] = 0.3
    moved, moved_valid = TrajectoryLossV5.edit_progress(shifted, weak, full)
    assert valid.item() and moved_valid.item()
    assert torch.equal(baseline[:, 1:], moved[:, 1:])
    assert moved[0, 0].item() == pytest.approx(0.3)


def test_degenerate_progress_direction_masks_all_progress_losses_without_nan():
    values = make_loss_inputs([0.2, 0.8], full_reference=0.0)
    result = call_loss(TrajectoryLossV5(), values)
    assert not result.progress_valid_mask.item()
    assert result.progress_loss.item() == 0.0
    assert result.monotonic_loss.item() == 0.0
    assert result.uniform_loss.item() == 0.0
    assert torch.isfinite(result.loss)


def test_monotonic_and_uniform_losses_use_actual_strength_spacing():
    strengths = torch.tensor([[0.1, 0.2, 0.8, 0.9]])
    reversed_values = make_loss_inputs([0.1, 0.8, 0.2, 0.9], strengths)
    linear_values = make_loss_inputs([0.1, 0.2, 0.8, 0.9], strengths)
    uneven_values = make_loss_inputs([0.1, 0.15, 0.85, 0.9], strengths)
    loss = TrajectoryLossV5()
    assert call_loss(loss, reversed_values).monotonic_loss.item() > 0
    assert call_loss(loss, linear_values).uniform_loss.item() == pytest.approx(0.0, abs=1e-7)
    assert call_loss(loss, uneven_values).uniform_loss.item() > 0


def test_loss_accepts_strict_subsets_without_endpoints_and_rejects_invalid_order():
    valid = make_loss_inputs([0.25, 0.5, 0.75], torch.tensor([[0.25, 0.5, 0.75]]))
    assert torch.isfinite(call_loss(TrajectoryLossV5(), valid).loss)
    invalid = list(valid)
    invalid[5] = torch.tensor([[0.5, 0.25, 0.75]])
    with pytest.raises(ValueError, match="strictly increasing"):
        call_loss(TrajectoryLossV5(), tuple(invalid))
    duplicate = list(valid)
    duplicate[5] = torch.tensor([[0.25, 0.25, 0.75]])
    with pytest.raises(ValueError, match="strictly increasing"):
        call_loss(TrajectoryLossV5(), tuple(duplicate))


def test_structure_loss_matches_target_direction_not_only_source_drift_budget():
    prediction = torch.zeros(1, 2, 1, 1)
    velocity = torch.zeros_like(prediction)
    noisy = -torch.ones_like(prediction)
    target = torch.ones_like(prediction)
    source = torch.zeros(1, 1, 1)
    strengths = torch.tensor([[0.2, 0.8]])
    result = TrajectoryLossV5()(
        prediction, velocity, noisy, torch.zeros(1), target, source, strengths, source, torch.ones_like(source)
    )
    assert result.structure_loss.item() > 0
    assert torch.all(result.structure_source_drift > 0)


class DummyAttentionWithProcessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.processor = FluxAttnProcessor()

    def set_processor(self, processor):
        self.processor = processor


class DummyTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = DummyAttentionWithProcessor()


class DummyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner_dim = 4
        self.config = type("Config", (), {"pooled_projection_dim": 3})()
        self.transformer_blocks = nn.ModuleList([DummyTransformerBlock() for _ in range(19)])
        self.single_transformer_blocks = nn.ModuleList([DummyTransformerBlock() for _ in range(38)])


def test_checkpoint_roundtrip_and_only_adapter_parameters_are_trainable(tmp_path):
    transformer = DummyTransformer()
    config = TrajectoryAdapterV5Config(hidden_size=4, pooled_projection_dim=3, adapter_dim=8, strength_dual_block_indices=(4,))
    adapter = FluxKontextStrengthSuppressionAdapterV5(transformer, config)
    adapter.attach()
    assert all(not parameter.requires_grad for parameter in transformer.parameters())
    assert all(parameter.requires_grad for parameter in adapter.parameters())
    adapter.save_pretrained(tmp_path)
    reloaded = FluxKontextStrengthSuppressionAdapterV5.from_pretrained(DummyTransformer(), tmp_path)
    for left, right in zip(adapter.parameters(), reloaded.parameters()):
        assert torch.equal(left, right)


class FakeTrajectoryAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))


class FakeModularPipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, *, strengths, generator, **kwargs):
        self.calls.append(strengths.detach().clone())
        return {"images": [[float(value)] for value in strengths[:, 0].tolist()]}


def test_public_pipeline_runs_each_strength_column_without_sorting():
    modular = FakeModularPipeline()
    pipeline = FluxKontextTrajectoryV5Pipeline(modular, FakeTrajectoryAdapter())
    generator = torch.Generator(device="cpu").manual_seed(123)
    single = pipeline(image=object(), prompt="x", strengths=[0.5], generator=generator)
    grid = pipeline(image=object(), prompt="x", strengths=[0.2, 0.5, 0.8], generator=generator)
    shuffled = pipeline(image=object(), prompt="x", strengths=[0.8, 0.2, 0.5], generator=generator)
    assert single.images[0] == pytest.approx([0.5])
    assert grid.images[0] == pytest.approx([0.2, 0.5, 0.8])
    assert shuffled.images[0] == pytest.approx([0.8, 0.2, 0.5])
    assert all(call.shape[1] == 1 for call in modular.calls)
