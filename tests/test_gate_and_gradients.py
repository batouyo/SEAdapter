import torch
from torch import nn

from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor

from trajectory_adapter.attention_processor import TrajectoryFluxAttnProcessor
from trajectory_adapter.config import DEFAULT_STRENGTHS
from trajectory_adapter.perceptual_gate import VaeTokenPerceptualGate
from trajectory_adapter.trajectory_metrics import gate_alignment_statistics


class _FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(1, 2, kernel_size=1)
        with torch.no_grad():
            self.conv_in.weight.copy_(torch.tensor([[[[1.0]]], [[[-1.0]]]]))
            self.conv_in.bias.fill_(1.0)
        self.mid_block = nn.Identity()
        self.up_blocks = nn.ModuleList([nn.Identity()])


class _FakeVae(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = _FakeDecoder()
        self.config = type("Config", (), {"scaling_factor": 1.0, "shift_factor": 0.0})()


def test_gate_scores_local_change_above_unchanged_tokens():
    source = torch.zeros(1, 16, 4)
    current = source.clone()
    current[:, 5] = 4.0
    gate = VaeTokenPerceptualGate(threshold=0.2, temperature=0.05, smoothing_kernel=1)
    scores = gate.token_scores(_FakeVae(), current, source, image_size=(8, 8), vae_scale_factor=1)
    assert scores.shape == (1, 16)
    assert scores.max() > scores.median()
    assert scores.max() > 0.2


def test_gate_alignment_metrics_measure_overlap_without_shape_broadcasting():
    teacher = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    dynamic = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    metrics = gate_alignment_statistics(teacher, dynamic)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert abs(metrics["iou"] - 1.0 / 3.0) < 1e-6


def test_backward_only_populates_adapter_gradients():
    torch.manual_seed(0)
    attention = FluxAttention(
        query_dim=32,
        heads=4,
        dim_head=8,
        out_dim=32,
        added_kv_proj_dim=32,
        processor=FluxAttnProcessor(),
    ).requires_grad_(False)
    processor = TrajectoryFluxAttnProcessor(
        source_attention=attention,
        adapter_dim=16,
        num_fourier_frequencies=4,
        enable_cross_strength=True,
        cross_lora_rank=4,
        cross_alpha_max=0.05,
    )
    hidden_states = torch.randn(7, 6, 32)
    encoder_hidden_states = torch.randn(7, 2, 32)
    output = processor(
        attention,
        hidden_states,
        encoder_hidden_states,
        trajectory_strengths=torch.tensor(DEFAULT_STRENGTHS).unsqueeze(0),
        trajectory_edit_mask=torch.ones(1, 3),
        trajectory_target_token_count=3,
    )[0]
    output.square().mean().backward()
    assert all(parameter.grad is None for parameter in attention.parameters())
    assert any(parameter.grad is not None for parameter in processor.parameters())
