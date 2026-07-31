import numpy as np
import torch

from ptcr.train_catcrops_cumulative_rotation_gate import (
    CumulativeRotationGate,
    _gate_features,
)


def test_cumulative_gate_is_causal_and_monotone() -> None:
    gate = CumulativeRotationGate(5, hidden=8)
    features = torch.randn(3, 6, 5)
    changed = features.clone()
    changed[:, 4:] = 1000.0
    first = gate(features)
    second = gate(changed)
    torch.testing.assert_close(first[:, :4], second[:, :4])
    assert torch.all(first[:, 1:] >= first[:, :-1])


def test_gate_features_are_finite_and_prefix_aligned() -> None:
    rng = np.random.default_rng(3)
    stable = rng.normal(size=(4, 5, 3))
    dynamic = rng.normal(size=(4, 5, 3))
    features, stable_p, dynamic_p = _gate_features(
        stable, dynamic, np.array([0, 1, 2, 3])
    )
    assert features.shape == (4, 5, 12)
    assert stable_p.shape == dynamic_p.shape == (4, 5, 3)
    assert np.isfinite(features).all()
