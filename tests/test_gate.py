import torch

from trajectory_adapter.perceptual_gate import VaeTokenPerceptualGate


def test_trajectory_gate_uses_any_strength_change_as_shared_edit_support():
    gate = VaeTokenPerceptualGate(threshold=0.5, temperature=0.1, smoothing_kernel=1)
    scores = torch.tensor(
        [
            [
                [0.1, 0.1, 0.1],
                [0.1, 0.2, 0.1],
                [0.1, 0.3, 0.1],
                [0.1, 0.4, 0.1],
                [0.1, 0.6, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 1.0, 0.1],
            ]
        ]
    )
    mask = gate.trajectory_mask_from_scores(scores)
    assert mask.shape == (1, 3)
    assert mask[0, 1] > 0.99
    assert mask[0, 0] < 0.02
    assert mask[0, 2] < 0.02


def test_trajectory_gate_rejects_per_branch_mask_as_its_input_contract():
    gate = VaeTokenPerceptualGate(smoothing_kernel=1)
    try:
        gate.to_soft_mask(torch.zeros(1, 7, 4))
    except ValueError as error:
        assert "[B, N]" in str(error)
    else:
        raise AssertionError("A per-strength Gate must not silently be treated as a trajectory Gate.")
