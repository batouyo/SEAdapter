import torch

from trajectory_adapter.config import DEFAULT_STRENGTHS
from trajectory_adapter.trajectory_layout import (
    prepare_strengths,
    repeat_over_trajectory,
    unflatten_trajectory,
)


def test_repeat_uses_identical_values_and_preserves_groups():
    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    repeated = repeat_over_trajectory(tensor)
    grouped = unflatten_trajectory(repeated)
    assert grouped.shape == (2, 7, 2)
    assert torch.equal(grouped[:, 0], tensor)
    assert torch.equal(grouped[:, 0], grouped[:, -1])
    assert not torch.equal(grouped[0], grouped[1])


def test_prepare_strengths_uses_exact_dataset_grid():
    strengths = prepare_strengths(DEFAULT_STRENGTHS, 2, torch.device("cpu"), torch.float32)
    assert strengths.shape == (2, 7)
    assert strengths[0, 1].item() == torch.tensor(1.0 / 6.0).item()
    assert strengths[0, 5].item() == torch.tensor(5.0 / 6.0).item()
