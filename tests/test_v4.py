import torch

from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor, FluxTransformer2DModel

from trajectory_adapter.config import DEFAULT_STRENGTHS
from trajectory_adapter.v3.adapter import FluxKontextTrajectoryAdapterV3
from trajectory_adapter.v3.config import TrajectoryAdapterV3Config
from trajectory_adapter.v4.adapter import FluxKontextTrajectoryAdapterV4
from trajectory_adapter.v4.config import TrajectoryAdapterV4Config
from trajectory_adapter.v4.cross_strength_attention import EndpointAnchoredCrossStrengthAttention
from trajectory_adapter.v4.losses import trajectory_v4_cross_rollout_loss


def make_attention():
    return FluxAttention(query_dim=32, heads=4, dim_head=8, out_dim=32, added_kv_proj_dim=32, processor=FluxAttnProcessor())


def make_transformer():
    return FluxTransformer2DModel(
        in_channels=16, out_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=8,
        num_attention_heads=4, joint_attention_dim=32, pooled_projection_dim=16, axes_dims_rope=(2, 2, 4),
    )


def config():
    return TrajectoryAdapterV4Config(hidden_size=32, adapter_dim=16, num_fourier_frequencies=4, strength_dual_block_indices=(0,), cross_dual_block_indices=(0,))


def test_v4_cross_is_zero_at_both_endpoints_and_high_noise():
    torch.manual_seed(0)
    cross = EndpointAnchoredCrossStrengthAttention(make_attention(), 16, 0.5, 2.0)
    states = torch.randn(1, 7, 3, 32)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    embeddings = torch.randn(1, 7, 16)
    gate = torch.zeros(1, 7, 3)
    assert torch.count_nonzero(cross(states, strengths, torch.zeros_like(strengths), embeddings, gate)) == 0
    torch.nn.init.normal_(cross.to_out.weight)
    late = cross(states, strengths, torch.zeros_like(strengths), embeddings, gate)
    high = cross(states, strengths, torch.full_like(strengths, 0.5), embeddings, gate)
    assert torch.count_nonzero(late[:, 0]) == 0
    assert torch.count_nonzero(late[:, -1]) == 0
    assert torch.count_nonzero(late[:, 1:-1]) > 0
    assert torch.count_nonzero(high) == 0


def test_v4_endpoints_are_readable_context_but_not_writable():
    torch.manual_seed(0)
    cross = EndpointAnchoredCrossStrengthAttention(make_attention(), 16, 0.5, 2.0)
    torch.nn.init.normal_(cross.to_out.weight)
    states = torch.randn(1, 7, 3, 32)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    embeddings = torch.randn(1, 7, 16)
    gate = torch.zeros(1, 7, 3)
    original = cross(states, strengths, torch.zeros_like(strengths), embeddings, gate)
    states[:, 0] += 100.0
    changed = cross(states, strengths, torch.zeros_like(strengths), embeddings, gate)
    assert torch.equal(original[:, 0], changed[:, 0])
    assert torch.equal(original[:, -1], changed[:, -1])
    assert not torch.equal(original[:, 1], changed[:, 1])


def test_v4_cross_keeps_trajectory_batches_isolated():
    cross = EndpointAnchoredCrossStrengthAttention(make_attention(), 16, 0.5, 2.0)
    torch.nn.init.normal_(cross.to_out.weight)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0).expand(2, -1)
    states = torch.randn(2, 7, 3, 32)
    embeddings = torch.randn(2, 7, 16)
    gate = torch.zeros(2, 7, 3)
    original = cross(states, strengths, torch.zeros_like(strengths), embeddings, gate)
    states[0] += 100.0
    changed = cross(states, strengths, torch.zeros_like(strengths), embeddings, gate)
    assert torch.equal(original[1], changed[1])


def test_v4_loss_includes_the_final_adjacent_pair():
    values = torch.zeros(1, 7, 2, 4)
    targets = torch.zeros_like(values)
    targets[:, -1] = 1.0
    output = trajectory_v4_cross_rollout_loss(
        values, values, values, values, values, targets, torch.zeros(1, 2, 4), torch.ones(1, 7, 2),
        torch.tensor([0.4]), torch.tensor([0.3]),
    )
    assert output.trajectory_loss > 0


def test_v4_stage_freezes_strength_and_only_trains_cross():
    adapter = FluxKontextTrajectoryAdapterV4(make_transformer(), config())
    adapter.set_training_stage("cross")
    assert all(not parameter.requires_grad for parameter in adapter.strength_encoder.parameters())
    assert all(not parameter.requires_grad for parameter in adapter.modulations.parameters())
    assert all(parameter.requires_grad for parameter in adapter.cross_attentions.parameters())


def test_v4_cross_residual_is_limited_to_ten_percent_of_native_attention():
    adapter = FluxKontextTrajectoryAdapterV4(make_transformer(), config()).attach()
    wrapper = adapter._active_wrappers[0]
    native = torch.ones(7, 3, 32)
    raw_cross = torch.full_like(native, 10.0)
    limited, _ = wrapper._limit_cross(native, raw_cross)
    ratio = limited.float().square().mean(dim=(1, 2)).sqrt() / native.float().square().mean(dim=(1, 2)).sqrt()
    assert torch.all(ratio <= 0.10001)


def test_v4_zero_initialized_cross_limiter_has_finite_gradient():
    adapter = FluxKontextTrajectoryAdapterV4(make_transformer(), config()).attach()
    wrapper = adapter._active_wrappers[0]
    native = torch.ones(7, 3, 32)
    raw_cross = torch.zeros_like(native, requires_grad=True)
    limited, _ = wrapper._limit_cross(native, raw_cross)
    limited.sum().backward()
    assert torch.isfinite(raw_cross.grad).all()
    assert torch.count_nonzero(raw_cross.grad) > 0


def test_v4_transfers_only_v3_strength_weights(tmp_path):
    v3_config = TrajectoryAdapterV3Config(hidden_size=32, adapter_dim=16, num_fourier_frequencies=4, strength_dual_block_indices=(0,), cross_dual_block_indices=(0,), enable_cross_strength=False)
    source = FluxKontextTrajectoryAdapterV3(make_transformer(), v3_config)
    torch.nn.init.normal_(source.modulations["dual_0"].projection[-1].weight)
    source.save_pretrained(tmp_path)
    target = FluxKontextTrajectoryAdapterV4(make_transformer(), config())
    target.load_strength_from_v3(tmp_path)
    assert torch.equal(target.modulations["dual_0"].projection[-1].weight, source.modulations["dual_0"].projection[-1].weight)
    assert torch.count_nonzero(target.cross_attentions["dual_0"].to_out.weight) == 0


def test_v4_cross_stage_can_load_a_v4_strength_stage_checkpoint(tmp_path):
    strength_config = TrajectoryAdapterV4Config(hidden_size=32, adapter_dim=16, num_fourier_frequencies=4, strength_dual_block_indices=(0,), cross_dual_block_indices=(0,), enable_cross_strength=False)
    source = FluxKontextTrajectoryAdapterV4(make_transformer(), strength_config)
    torch.nn.init.normal_(source.modulations["dual_0"].projection[-1].weight)
    source.save_pretrained(tmp_path)
    target = FluxKontextTrajectoryAdapterV4(make_transformer(), config())
    target.load_strength_checkpoint(tmp_path)
    assert torch.equal(target.modulations["dual_0"].projection[-1].weight, source.modulations["dual_0"].projection[-1].weight)
    assert torch.count_nonzero(target.cross_attentions["dual_0"].to_out.weight) == 0


def test_v4_cross_only_weights_cannot_change_both_endpoints():
    torch.manual_seed(0)
    transformer = make_transformer().eval()
    adapter = FluxKontextTrajectoryAdapterV4(transformer, config()).attach()
    torch.nn.init.normal_(adapter.cross_attentions["dual_0"].to_out.weight)
    hidden = torch.randn(1, 6, 16).expand(7, -1, -1).contiguous()
    context = torch.randn(1, 2, 32).expand(7, -1, -1).contiguous()
    pooled = torch.randn(1, 16).expand(7, -1).contiguous()
    timestep = torch.full((7,), 0.2)
    txt_ids = torch.zeros(2, 3)
    img_ids = torch.zeros(6, 3)
    kwargs = {"trajectory_strengths": torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0), "trajectory_sigma": torch.zeros(1, 7), "trajectory_edit_activation": torch.zeros(1, 7, 3), "trajectory_target_token_count": 3}
    with torch.no_grad():
        crossed = transformer(hidden, context, pooled_projections=pooled, timestep=timestep, txt_ids=txt_ids, img_ids=img_ids, joint_attention_kwargs=kwargs, return_dict=False)[0]
    with torch.no_grad():
        adapter.cross_attentions["dual_0"].to_out.weight.zero_()
    with torch.no_grad():
        baseline = transformer(hidden, context, pooled_projections=pooled, timestep=timestep, txt_ids=txt_ids, img_ids=img_ids, joint_attention_kwargs=kwargs, return_dict=False)[0]
    assert torch.equal(crossed[0], baseline[0])
    assert torch.equal(crossed[-1], baseline[-1])
