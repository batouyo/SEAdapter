import torch

from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor

from trajectory_adapter.config import DEFAULT_STRENGTHS
from trajectory_adapter.mv_style_trajectory_attention import MVStyleTrajectoryAttention
from trajectory_adapter.strength_conditioning import StrengthConditioningResidual


def make_dual_attention() -> FluxAttention:
    return FluxAttention(
        query_dim=32,
        heads=4,
        dim_head=8,
        out_dim=32,
        added_kv_proj_dim=32,
        processor=FluxAttnProcessor(),
    )


def make_cross_attention() -> MVStyleTrajectoryAttention:
    return MVStyleTrajectoryAttention(
        source_attention=make_dual_attention(),
        strength_embedding_dim=16,
        lora_rank=4,
        alpha_max=0.05,
    )


def test_zero_initialized_residuals_are_exactly_zero():
    torch.manual_seed(0)
    hidden_states = torch.randn(2, 7, 5, 32)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0).expand(2, -1)
    conditioner = StrengthConditioningResidual(32, 16, 4)
    embedding = conditioner.encode(strengths)
    strength_residual = conditioner(hidden_states, strengths, embedding)
    cross_residual = make_cross_attention()(hidden_states, strengths, embedding, torch.ones(2, 5))
    assert torch.count_nonzero(strength_residual) == 0
    assert torch.count_nonzero(cross_residual) == 0


def test_endpoint_scales_are_hard_anchors_after_training_weights_change():
    torch.manual_seed(0)
    hidden_states = torch.randn(1, 7, 3, 32)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    conditioner = StrengthConditioningResidual(32, 16, 4)
    cross_attention = make_cross_attention()
    torch.nn.init.normal_(conditioner.up.weight)
    with torch.no_grad():
        cross_attention.alpha_unconstrained.fill_(2.0)
    embedding = conditioner.encode(strengths)
    strength_residual = conditioner(hidden_states, strengths, embedding)
    cross_residual = cross_attention(hidden_states, strengths, embedding, torch.ones(1, 3))
    assert torch.count_nonzero(strength_residual[:, -1]) == 0
    assert torch.count_nonzero(cross_residual[:, 0]) == 0
    assert torch.count_nonzero(cross_residual[:, -1]) == 0
    assert torch.count_nonzero(strength_residual[:, 0]) > 0


def test_cross_difference_is_zero_when_all_strength_features_match():
    torch.manual_seed(0)
    hidden_states = torch.randn(1, 1, 4, 32).expand(1, 7, -1, -1).contiguous()
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    embedding = torch.randn(1, 7, 16)
    cross_attention = make_cross_attention()
    with torch.no_grad():
        cross_attention.alpha_unconstrained.fill_(2.0)
        torch.nn.init.normal_(cross_attention.query_strength.weight)
        torch.nn.init.normal_(cross_attention.key_strength.weight)
        torch.nn.init.normal_(cross_attention.relative_strength_bias[-1].weight)
    output = cross_attention(hidden_states, strengths, embedding, torch.tensor([[0.0, 1.0, 0.0, 1.0]]))
    assert torch.allclose(output, torch.zeros_like(output), atol=1e-6, rtol=0.0)


def test_edit_region_routing_only_allows_self_and_neighbours():
    mask = MVStyleTrajectoryAttention.local_attention_mask(7, torch.device("cpu"))
    expected = torch.zeros(7, 7, dtype=torch.bool)
    for index in range(7):
        expected[index, max(0, index - 1) : min(7, index + 2)] = True
    assert torch.equal(mask, expected)
    assert not mask[0, 2]
    assert not mask[3, 6]


def test_float32_strengths_can_drive_bfloat16_adapter():
    hidden_states = torch.randn(1, 7, 3, 32, dtype=torch.bfloat16)
    strengths = torch.tensor(DEFAULT_STRENGTHS, dtype=torch.float32).unsqueeze(0)
    conditioner = StrengthConditioningResidual(32, 16, 4).to(dtype=torch.bfloat16)
    output = conditioner(hidden_states, strengths)
    assert output.dtype == torch.bfloat16
