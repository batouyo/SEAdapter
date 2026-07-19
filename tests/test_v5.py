from __future__ import annotations

import pytest
import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttnProcessor, FluxTransformerBlock

from trajectory_adapter.v5.adapter import FluxKontextStrengthSuppressionAdapterV5
from trajectory_adapter.v5.config import TrajectoryAdapterV5Config
from trajectory_adapter.v5.dual_block import TrajectoryFluxDualBlockV5
from trajectory_adapter.v5.losses import LowFrequencyLatentStructure, TrajectoryLossV5
from trajectory_adapter.v5.pipeline_inputs import prepare_strengths_v5
from trajectory_adapter.v5.strength_gate import MonotonicSuppressionGate
from trajectory_adapter.v5.strength_modulation import TargetStrengthSuppressionModulation


def make_modulation(hidden: int = 4) -> TargetStrengthSuppressionModulation:
    return TargetStrengthSuppressionModulation(
        adapter_dim=8, hidden_size=hidden, pooled_projection_dim=3, temb_dim=hidden,
        num_scalar_frequencies=2, knot_count=8, limit=1.0,
    )


def conditioning(count: int, hidden: int = 4):
    return torch.randn(count, 3), torch.randn(count, hidden)


def test_monotonic_gate_has_exact_endpoint_and_ordering():
    gate = MonotonicSuppressionGate(context_dim=6, knot_count=9)
    context = torch.randn(32, 6)
    suppression = torch.linspace(0, 1, 32)
    values = gate(suppression, context)
    assert values[0].item() == 0.0
    # Each context has its own monotone spline; test it across all c values.
    one_context = torch.randn(1, 6).expand(32, -1)
    values = gate(suppression, one_context)
    assert torch.all(values[1:] >= values[:-1])
    assert values[-1].item() == pytest.approx(1.0)


def test_s1_modulation_is_exact_zero_even_after_training_weights_change():
    module = make_modulation()
    with torch.no_grad():
        module.output_projection[-1].weight.normal_()
        module.output_projection[-1].bias.normal_()
    pooled, temb = conditioning(3)
    deltas = module(torch.tensor([0.0, 0.5, 1.0]), pooled, temb, flattened_batch=3)
    for delta in deltas:
        assert torch.count_nonzero(delta[-1]) == 0
        assert torch.count_nonzero(delta[0]) > 0


def test_zero_initialized_output_has_finite_nonzero_gradient():
    module = make_modulation()
    pooled, temb = conditioning(3)
    loss = sum(delta.square().sum() for delta in module(torch.tensor([0.0, 0.5, 1.0]), pooled, temb, 3))
    # Squared zero output would have zero gradient.  Use a linear objective to
    # test that the zero output layer can leave its required native-parity init.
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
        # This matches DummyBlock's unmodulated arithmetic for parity testing.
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
    assert torch.equal(output_hidden[1], native_hidden[1])  # s=1 remains exact native Flux.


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
    grouped = module(strengths.unsqueeze(0), pooled, temb, 3)[0]
    single = module(strengths[1:2], pooled[1:2], temb[1:2], 1)[0]
    reordered = module(strengths[[2, 0, 1]].unsqueeze(0), pooled[[2, 0, 1]], temb[[2, 0, 1]], 3)[0]
    assert torch.equal(grouped[1], single[0])
    assert torch.equal(grouped, reordered[[1, 2, 0]])


def test_prepare_strengths_preserves_order_and_supports_non_square_batch_layout():
    values = prepare_strengths_v5([[0.7, 0.1], [0.2, 1.0]], 2, torch.device("cpu"))
    assert values.shape == (2, 2)
    assert torch.equal(values, torch.tensor([[0.7, 0.1], [0.2, 1.0]]))
    features = LowFrequencyLatentStructure()(torch.randn(2, 3, 6, 4), grid_shape=(2, 3))
    assert features.shape == (2, 3, 6, 4)


def make_loss_inputs(progress: list[float]):
    values = torch.tensor(progress, dtype=torch.float32).view(1, len(progress), 1, 1)
    zeros = torch.zeros_like(values)
    strengths = torch.linspace(0, 1, len(progress)).view(1, -1)
    return zeros, zeros, values, values, torch.zeros(1, 1, 1), strengths


def test_monotonic_loss_is_positive_for_reversed_progress():
    prediction, velocity, noisy, target, source, strengths = make_loss_inputs([0.0, 0.8, 0.2, 1.0])
    result = TrajectoryLossV5()(prediction, velocity, noisy, torch.zeros(1), target, source, strengths)
    assert result.monotonic_loss.item() > 0
    assert result.monotonic_violations.sum().item() == 1


def test_uniform_loss_is_zero_for_linear_progress_and_positive_when_uneven():
    loss = TrajectoryLossV5()
    linear = make_loss_inputs([0.0, 1 / 3, 2 / 3, 1.0])
    uneven = make_loss_inputs([0.0, 0.1, 0.8, 1.0])
    linear_result = loss(*linear[:3], torch.zeros(1), *linear[3:])
    uneven_result = loss(*uneven[:3], torch.zeros(1), *uneven[3:])
    assert linear_result.uniform_loss.item() == pytest.approx(0.0, abs=1e-7)
    assert uneven_result.uniform_loss.item() > 0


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
