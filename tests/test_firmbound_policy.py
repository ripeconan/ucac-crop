import numpy as np

from ptcr.evaluate_firmbound_gp import _first_stop, _policy_metrics


def test_first_stop_forces_horizon_and_uses_first_hit() -> None:
    stopping = np.array([[0.8, 0.4, 0.2], [0.9, 0.7, 0.3]], dtype=np.float32)
    continuation = np.array([[0.7, 0.5], [0.8, 0.6]], dtype=np.float32)
    np.testing.assert_array_equal(_first_stop(stopping, continuation), [1, 2])


def test_policy_metrics_excludes_unknown_flat_labels() -> None:
    posterior = np.array(
        [[[0.9, 0.1], [0.8, 0.2]], [[0.2, 0.8], [0.1, 0.9]]], dtype=np.float32
    )
    continuation = np.zeros((2, 1), dtype=np.float32)
    metrics = _policy_metrics(
        posterior, np.array([0, -1]), continuation, [5, 10], cost=0.1
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["samples"] == 1
    assert metrics["total_samples"] == 2
    assert metrics["unknown_label_samples"] == 1
