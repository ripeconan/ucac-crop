import numpy as np

from ptcr.evaluate_flat_hsc import (
    _flat_metrics,
    _flat_predictions,
    _monotone_projection,
    _trajectory_metrics,
)


def test_flat_hsc_uses_only_root_and_official_leaves() -> None:
    posterior = np.array([[0.7, 0.3], [0.55, 0.45]], dtype=np.float32)
    predictions = _flat_predictions(posterior, 0.6)
    assert predictions.tolist() == [1, 0]
    metrics = _flat_metrics(predictions, np.array([0, 1]))
    assert metrics["wrong_branch_rate"] == 0.0
    assert metrics["information_coverage"] == 0.5


def test_flat_projection_locks_the_first_published_leaf() -> None:
    trajectory = np.array([[0, 2, 0, 1], [0, 0, 1, 1]], dtype=np.int32)
    projected = _monotone_projection(trajectory)
    assert projected.tolist() == [[0, 2, 2, 2], [0, 0, 1, 1]]
    metrics = _trajectory_metrics(trajectory, np.array([0, 0]), [1, 2, 3, 4])
    assert metrics["branch_contradictions"] == 1
