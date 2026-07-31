from __future__ import annotations

import numpy as np
import torch

from ptcr.train_catcrops_sitcal import (
    SeedInvariantTreeCalibrator,
    source_partition,
    tree_calibration_objective,
)


def test_calibrator_is_identity_initialized_in_probability_space() -> None:
    torch.manual_seed(1)
    model = SeedInvariantTreeCalibrator(classes=3, cutoffs=2, hidden=4)
    logits = torch.randn(2, 2, 3)

    calibrated, residual = model(logits)

    torch.testing.assert_close(calibrated.softmax(-1), logits.softmax(-1))
    torch.testing.assert_close(residual, torch.zeros_like(residual))


def test_source_partition_is_disjoint_deterministic_and_complete() -> None:
    train_a, validation_a = source_partition(101)
    train_b, validation_b = source_partition(101)

    assert np.array_equal(train_a, train_b)
    assert np.array_equal(validation_a, validation_b)
    assert len(np.intersect1d(train_a, validation_a)) == 0
    assert np.array_equal(np.sort(np.concatenate((train_a, validation_a))), np.arange(101))


def test_consistency_term_vanishes_for_identical_seed_views() -> None:
    logits = torch.tensor(
        [
            [[[2.0, 0.0], [1.0, 0.0]]],
            [[[2.0, 0.0], [1.0, 0.0]]],
        ]
    )
    descendants = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0])

    loss, metrics = tree_calibration_objective(
        logits,
        torch.zeros_like(logits),
        labels,
        descendants,
        tree_weight=0.5,
        consistency_weight=1.0,
    )

    assert torch.isfinite(loss)
    assert metrics["tree_mass_variance"] == 0.0
