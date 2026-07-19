import torch

from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor, FluxTransformer2DModel

from trajectory_adapter.config import DEFAULT_STRENGTHS
from trajectory_adapter.v3.adapter import FluxKontextTrajectoryAdapterV3
from trajectory_adapter.v3.config import TrajectoryAdapterV3Config
from trajectory_adapter.v3.cross_strength_attention import DirectCrossStrengthAttention
from trajectory_adapter.v3.losses import trajectory_v3_flow_matching_loss
from trajectory_adapter.v3.perceptual_gate import VaeTokenPerStrengthGate
from trajectory_adapter.v3.strength_modulation import FourierStrengthEncoder, TargetStrengthModulation


def make_dual_attention() -> FluxAttention:
    return FluxAttention(
        query_dim=32,
        heads=4,
        dim_head=8,
        out_dim=32,
        added_kv_proj_dim=32,
        processor=FluxAttnProcessor(),
    )


def make_tiny_transformer() -> FluxTransformer2DModel:
    return FluxTransformer2DModel(
        in_channels=16,
        out_channels=16,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=8,
        num_attention_heads=4,
        joint_attention_dim=32,
        pooled_projection_dim=16,
        axes_dims_rope=(2, 2, 4),
    )


def tiny_config() -> TrajectoryAdapterV3Config:
    return TrajectoryAdapterV3Config(
        hidden_size=32,
        adapter_dim=16,
        num_fourier_frequencies=4,
        strength_dual_block_indices=(0,),
        cross_dual_block_indices=(0,),
    )


def test_v3_strength_modulation_is_zero_initialized_and_only_s1_is_hard_anchored():
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    encoder = FourierStrengthEncoder(16, 4)
    modulation = TargetStrengthModulation(16, 32, 1.0)
    zero_deltas = modulation(encoder(strengths), strengths)
    assert all(torch.count_nonzero(delta) == 0 for delta in zero_deltas)
    torch.nn.init.normal_(modulation.projection[-1].weight)
    trained_deltas = modulation(encoder(strengths), strengths)
    assert all(torch.count_nonzero(delta[:, -1]) == 0 for delta in trained_deltas)
    assert any(torch.count_nonzero(delta[:, 0]) > 0 for delta in trained_deltas)


def test_v3_direct_cross_is_zero_initialized_and_only_locks_s1_query():
    torch.manual_seed(0)
    attention = make_dual_attention().requires_grad_(False)
    cross = DirectCrossStrengthAttention(attention, strength_embedding_dim=16)
    assert all(parameter.requires_grad for parameter in cross.to_query.parameters())
    assert all(parameter.requires_grad for parameter in cross.to_key.parameters())
    assert all(parameter.requires_grad for parameter in cross.to_value.parameters())
    states = torch.randn(1, 7, 3, 32)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    embeddings = torch.randn(1, 7, 16)
    activation = torch.zeros(1, 7, 3)
    assert torch.count_nonzero(cross(states, strengths, embeddings, activation)) == 0
    torch.nn.init.normal_(cross.to_out.weight)
    output = cross(states, strengths, embeddings, activation)
    assert torch.count_nonzero(output[:, 0]) > 0
    assert torch.count_nonzero(output[:, -1]) == 0


def test_v3_cross_keeps_trajectory_batches_isolated():
    torch.manual_seed(0)
    cross = DirectCrossStrengthAttention(make_dual_attention(), strength_embedding_dim=16)
    torch.nn.init.normal_(cross.to_out.weight)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0).expand(2, -1)
    embeddings = torch.randn(2, 7, 16)
    activation = torch.zeros(2, 7, 3)
    states = torch.randn(2, 7, 3, 32)
    original = cross(states, strengths, embeddings, activation)
    states[0] = states[0] + 100.0
    changed = cross(states, strengths, embeddings, activation)
    assert torch.equal(original[1], changed[1])


def test_v3_cross_output_projection_receives_first_gradient_then_qkv_receive_second():
    torch.manual_seed(0)
    cross = DirectCrossStrengthAttention(make_dual_attention().requires_grad_(False), strength_embedding_dim=16)
    optimizer = torch.optim.SGD(cross.parameters(), lr=0.1)
    states = torch.randn(1, 7, 3, 32)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    embeddings = torch.randn(1, 7, 16)
    activation = torch.zeros(1, 7, 3)
    target = torch.randn(1, 7, 3, 32)
    (cross(states, strengths, embeddings, activation) - target).square().mean().backward()
    assert cross.to_out.weight.grad is not None
    assert cross.to_query.weight.grad is not None
    assert torch.count_nonzero(cross.to_query.weight.grad) == 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (cross(states, strengths, embeddings, activation) - target).square().mean().backward()
    assert cross.to_query.weight.grad is not None
    assert cross.to_key.weight.grad is not None
    assert cross.to_value.weight.grad is not None


def test_v3_neighbour_relation_uses_strength_rank_not_batch_slot():
    strengths = torch.tensor([[1.0, 0.0, 0.5, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 3.0, 5.0 / 6.0]])
    mask = DirectCrossStrengthAttention._neighbour_mask(strengths)[0]
    assert mask[1, 3]
    assert mask[3, 5]
    assert not mask[1, 5]
    assert not mask[0, 1]


def test_v3_gate_keeps_per_strength_activation_and_support():
    gate = VaeTokenPerStrengthGate(threshold=0.2, temperature=0.05, smoothing_kernel=1)
    scores = torch.tensor([[[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]])
    activation = gate.activation_from_scores(scores)
    assert activation.shape == scores.shape
    assert activation[0, 0, 1] > 0.99
    assert activation[0, 1, 1] < 0.1
    assert torch.equal(gate.support(activation), activation.amax(dim=1))


def test_v3_flow_loss_excludes_fixed_endpoint_and_masks_optional_terms():
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    prediction = torch.zeros(1, 7, 2, 4)
    prediction[:, -1] = 10.0
    target_velocity = torch.zeros_like(prediction)
    noisy = torch.zeros_like(prediction)
    targets = torch.zeros_like(prediction)
    source = torch.zeros(1, 2, 4)
    activation = torch.zeros(1, 7, 2)
    output = trajectory_v3_flow_matching_loss(
        prediction,
        target_velocity,
        noisy,
        targets,
        source,
        strengths,
        activation,
        torch.full((1, 7), 0.5),
    )
    assert output.flow_loss == 0
    assert output.endpoint_loss > 0
    assert output.adjacent_loss == 0


def test_v3_zero_init_matches_tiny_flux_and_s1_remains_native_after_training_weights_change():
    torch.manual_seed(0)
    transformer = make_tiny_transformer().eval()
    hidden_states = torch.randn(1, 6, 16).expand(7, -1, -1).contiguous()
    encoder_hidden_states = torch.randn(1, 2, 32).expand(7, -1, -1).contiguous()
    pooled_projections = torch.randn(1, 16).expand(7, -1).contiguous()
    timestep = torch.full((7,), 0.5)
    txt_ids = torch.zeros(2, 3)
    txt_ids[:, 0] = torch.arange(2)
    img_ids = torch.zeros(6, 3)
    img_ids[:, 1] = torch.arange(6)
    with torch.no_grad():
        baseline = transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
    adapter = FluxKontextTrajectoryAdapterV3(transformer, tiny_config()).attach()
    kwargs = {
        "trajectory_strengths": torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0),
        "trajectory_edit_activation": torch.ones(1, 7, 3),
        "trajectory_target_token_count": 3,
    }
    with torch.no_grad():
        zero_output = transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            txt_ids=txt_ids,
            img_ids=img_ids,
            joint_attention_kwargs=kwargs,
            return_dict=False,
        )[0]
    assert torch.equal(zero_output, baseline)
    torch.nn.init.normal_(adapter.modulations["dual_0"].projection[-1].weight)
    torch.nn.init.normal_(adapter.cross_attentions["dual_0"].to_out.weight)
    with torch.no_grad():
        trained_output = transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            txt_ids=txt_ids,
            img_ids=img_ids,
            joint_attention_kwargs=kwargs,
            return_dict=False,
        )[0]
    assert torch.equal(trained_output[-1], baseline[-1])


def test_v3_checkpoint_roundtrip_keeps_full_cross_attention(tmp_path):
    torch.manual_seed(0)
    transformer = make_tiny_transformer()
    base_state = {name: value.detach().clone() for name, value in transformer.state_dict().items()}
    adapter = FluxKontextTrajectoryAdapterV3(transformer, tiny_config()).attach()
    torch.nn.init.normal_(adapter.cross_attentions["dual_0"].to_query.weight)
    torch.nn.init.normal_(adapter.cross_attentions["dual_0"].to_out.weight)
    adapter.save_pretrained(tmp_path)

    second_transformer = make_tiny_transformer()
    second_transformer.load_state_dict(base_state)
    loaded = FluxKontextTrajectoryAdapterV3.from_pretrained(second_transformer, tmp_path)
    expected = {name: parameter for name, parameter in adapter.named_parameters() if parameter.requires_grad}
    actual = {name: parameter for name, parameter in loaded.named_parameters() if parameter.requires_grad}
    assert expected.keys() == actual.keys()
    for name in expected:
        assert torch.equal(expected[name], actual[name])


def test_v3_can_initialize_combined_adapter_from_strength_only_checkpoint(tmp_path):
    torch.manual_seed(0)
    strength_transformer = make_tiny_transformer()
    strength_config = TrajectoryAdapterV3Config(
        hidden_size=32,
        adapter_dim=16,
        num_fourier_frequencies=4,
        strength_dual_block_indices=(0,),
        cross_dual_block_indices=(0,),
        enable_cross_strength=False,
    )
    strength_adapter = FluxKontextTrajectoryAdapterV3(strength_transformer, strength_config)
    torch.nn.init.normal_(strength_adapter.modulations["dual_0"].projection[-1].weight)
    strength_adapter.save_pretrained(tmp_path)

    combined_adapter = FluxKontextTrajectoryAdapterV3(make_tiny_transformer(), tiny_config())
    combined_adapter.load_matching_weights(tmp_path)
    assert torch.equal(
        combined_adapter.modulations["dual_0"].projection[-1].weight,
        strength_adapter.modulations["dual_0"].projection[-1].weight,
    )
    assert torch.count_nonzero(combined_adapter.cross_attentions["dual_0"].to_out.weight) == 0
