import torch

from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor, FluxTransformer2DModel

from trajectory_adapter.adapter import FluxKontextTrajectoryAdapter
from trajectory_adapter.attention_processor import TrajectoryFluxAttnProcessor
from trajectory_adapter.config import DEFAULT_STRENGTHS, TrajectoryAdapterConfig


def make_dual_attention() -> FluxAttention:
    return FluxAttention(
        query_dim=32,
        heads=4,
        dim_head=8,
        out_dim=32,
        added_kv_proj_dim=32,
        processor=FluxAttnProcessor(),
    )


def make_processor(attention: FluxAttention, enable_cross_strength: bool = True) -> TrajectoryFluxAttnProcessor:
    return TrajectoryFluxAttnProcessor(
        source_attention=attention,
        adapter_dim=16,
        num_fourier_frequencies=4,
        enable_cross_strength=enable_cross_strength,
        cross_lora_rank=4,
        cross_alpha_max=0.05,
    )


def test_processor_zero_init_matches_flux_and_keeps_source_and_endpoint_anchored():
    torch.manual_seed(0)
    attention = make_dual_attention()
    hidden_states = torch.randn(7, 6, 32)
    encoder_hidden_states = torch.randn(7, 2, 32)
    baseline = FluxAttnProcessor()(attention, hidden_states, encoder_hidden_states)
    processor = make_processor(attention)
    strengths = torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0)
    adapted = processor(
        attention,
        hidden_states,
        encoder_hidden_states,
        trajectory_strengths=strengths,
        trajectory_edit_mask=torch.ones(1, 3),
        trajectory_target_token_count=3,
    )
    assert torch.equal(adapted[0], baseline[0])
    assert torch.equal(adapted[1], baseline[1])

    torch.nn.init.normal_(processor.strength_residual.up.weight)
    with torch.no_grad():
        processor.cross_strength.alpha_unconstrained.fill_(2.0)
    trained_output = processor(
        attention,
        hidden_states,
        encoder_hidden_states,
        trajectory_strengths=strengths,
        trajectory_edit_mask=torch.ones(1, 3),
        trajectory_target_token_count=3,
    )[0]
    assert torch.equal(trained_output[-1], baseline[0][-1])
    assert not torch.equal(trained_output[0, :3], baseline[0][0, :3])
    assert torch.equal(trained_output[0, 3:], baseline[0][0, 3:])


def make_tiny_transformer():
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


def tiny_config() -> TrajectoryAdapterConfig:
    return TrajectoryAdapterConfig(
        hidden_size=32,
        adapter_dim=16,
        num_fourier_frequencies=4,
        strength_dual_block_indices=(0,),
        cross_dual_block_indices=(0,),
        cross_lora_rank=4,
    )


def test_zero_init_matches_complete_tiny_flux_and_s1_stays_native():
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

    adapter = FluxKontextTrajectoryAdapter(transformer, tiny_config()).attach()
    attention_kwargs = {
        "trajectory_strengths": torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0),
        "trajectory_edit_mask": torch.ones(1, 3),
        "trajectory_target_token_count": 3,
        "trajectory_text_token_count": 2,
    }
    with torch.no_grad():
        zero_output = transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            txt_ids=txt_ids,
            img_ids=img_ids,
            joint_attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
    assert torch.equal(zero_output, baseline)

    processor = adapter.processors["dual_0"]
    torch.nn.init.normal_(processor.strength_residual.up.weight)
    with torch.no_grad():
        processor.cross_strength.alpha_unconstrained.fill_(2.0)
    with torch.no_grad():
        trained_output = transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            txt_ids=txt_ids,
            img_ids=img_ids,
            joint_attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
    assert torch.equal(trained_output[-1], baseline[-1])


def test_adapter_checkpoint_saves_only_trainable_v2_tensors_and_roundtrips(tmp_path):
    torch.manual_seed(0)
    transformer = make_tiny_transformer()
    base_state = {name: value.detach().clone() for name, value in transformer.state_dict().items()}
    original_dual_processor = transformer.transformer_blocks[0].attn.processor
    adapter = FluxKontextTrajectoryAdapter(transformer, tiny_config()).attach()
    torch.nn.init.normal_(adapter.processors["dual_0"].strength_residual.up.weight)
    adapter.save_pretrained(tmp_path)

    from safetensors.torch import load_file

    saved = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert saved
    assert all("_base" not in name and "norm_query" not in name and "norm_key" not in name for name in saved)

    second_transformer = make_tiny_transformer()
    second_transformer.load_state_dict(base_state)
    loaded = FluxKontextTrajectoryAdapter.from_pretrained(second_transformer, tmp_path)
    expected = {name: parameter for name, parameter in adapter.named_parameters() if parameter.requires_grad}
    actual = {name: parameter for name, parameter in loaded.named_parameters() if parameter.requires_grad}
    assert expected.keys() == actual.keys()
    for name in expected:
        assert torch.equal(expected[name], actual[name])

    adapter.detach()
    assert transformer.transformer_blocks[0].attn.processor is original_dual_processor
