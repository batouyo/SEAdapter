import json

import torch
from PIL import Image

from trajectory_adapter.dataset import TrajectoryStripDataset
from trajectory_adapter.losses import trajectory_flow_matching_loss
from trajectory_adapter.training_schedule import build_training_sigma_schedule


def test_dataset_extracts_middle_seven_frames(tmp_path):
    sample_dir = tmp_path / "sample_images"
    sample_dir.mkdir()
    panels = [Image.new("RGB", (8, 8), color=(index, index, index)) for index in range(9)]
    strip = Image.new("RGB", (72, 8))
    for index, panel in enumerate(panels):
        strip.paste(panel, (8 * index, 0))
    strip.save(sample_dir / "image_0_nsamples_7.png")
    metadata = [{"image_name": "image_0.png", "edit_instruction": "add_a_hat", "category": "appearance_change"}]
    (tmp_path / "sample_data_w_scores_500.json").write_text(json.dumps(metadata), encoding="utf-8")

    example = TrajectoryStripDataset(tmp_path, image_size=8)[0]
    values = ((example["target_pixel_values"][:, 0, 0, 0] + 1) * 255 / 2).round()
    assert torch.equal(values, torch.arange(1, 8, dtype=values.dtype))
    assert torch.equal(example["source_pixel_values"], example["target_pixel_values"][0])
    assert example["prompt"] == "add a hat"


def test_loss_ignores_fixed_endpoint_in_flow_term_and_aligns_deltas():
    prediction = torch.zeros(1, 7, 2, 2)
    target = torch.zeros_like(prediction)
    target[:, -1] = 10
    strengths = torch.linspace(0, 1, 7).unsqueeze(0)
    output = trajectory_flow_matching_loss(prediction, target, strengths, delta_weight=0)
    assert output.flow_loss == 0
    assert output.endpoint_loss > 0


def test_loss_always_excludes_delta_pair_that_touches_fixed_s1():
    prediction = torch.zeros(1, 7, 2, 2)
    target = torch.zeros_like(prediction)
    target[:, -1] = 10
    strengths = torch.linspace(0, 1, 7).unsqueeze(0)

    output = trajectory_flow_matching_loss(prediction, target, strengths, delta_weight=1.0)
    assert output.delta_loss == 0
    assert output.delta_mse_per_pair.shape == (1, 5)


def test_native_training_schedule_uses_full_shifted_grid():
    from diffusers import FlowMatchEulerDiscreteScheduler

    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    plain = build_training_sigma_schedule(scheduler, "none", image_sequence_length=1024, device=torch.device("cpu"))
    native = build_training_sigma_schedule(scheduler, "native", image_sequence_length=1024, device=torch.device("cpu"))
    assert len(native.sigmas) == scheduler.config.num_train_timesteps
    assert native.dynamic_shift_mu is not None
    assert torch.all((native.sigmas > 0) & (native.sigmas <= 1))
    assert not torch.equal(plain.sigmas, native.sigmas)
    assert torch.equal(native.timesteps, native.sigmas * scheduler.config.num_train_timesteps)
