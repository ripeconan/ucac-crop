import numpy as np

from ptcr.hsc import HcatHierarchy
from ptcr.tree_time import (
    _is_legal_descendant,
    fit_cat_tree_time,
    fit_hcat_tree_time,
    rollout_cat_tree_time,
    rollout_hcat_tree_time,
)


def test_cat_tree_time_is_hold_or_descend_and_forces_horizon() -> None:
    # Early times ambiguous; late times perfect for class 1.
    posterior = np.full((4, 3, 2), 0.5, dtype=np.float64)
    posterior[:, -1, 1] = 0.95
    posterior[:, -1, 0] = 0.05
    labels = np.array([1, 1, 1, 1])
    fit = fit_cat_tree_time(posterior, labels, waiting_cost=0.01, risk_target=0.2, n_bins=8)
    trajectory = rollout_cat_tree_time(posterior, fit)
    assert trajectory.shape == (4, 3)
    # Never revises away from a published leaf.
    for row in trajectory:
        published = row[row > 0]
        if len(published):
            assert np.all(published == published[0])
    # Horizon forces a leaf.
    assert np.all(trajectory[:, -1] > 0)


def test_cat_tree_time_low_cost_prefers_waiting() -> None:
    rng = np.random.default_rng(0)
    n, t, c = 64, 4, 3
    logits = rng.normal(size=(n, t, c))
    # Gradually more informative.
    for time_index in range(t):
        logits[:, time_index, 0] += 0.2 * time_index
    posterior = np.exp(logits)
    posterior /= posterior.sum(axis=2, keepdims=True)
    labels = posterior[:, -1].argmax(axis=1)
    cheap = fit_cat_tree_time(posterior, labels, waiting_cost=1e-6, risk_target=0.5, n_bins=10)
    expensive = fit_cat_tree_time(posterior, labels, waiting_cost=0.2, risk_target=0.5, n_bins=10)
    cheap_traj = rollout_cat_tree_time(posterior, cheap)
    expensive_traj = rollout_cat_tree_time(posterior, expensive)
    cheap_first = (cheap_traj > 0).argmax(axis=1).astype(float)
    expensive_first = (expensive_traj > 0).argmax(axis=1).astype(float)
    # Higher waiting cost should not stop later on average.
    assert expensive_first.mean() <= cheap_first.mean() + 0.25


def test_legal_descendant_on_hcat() -> None:
    hierarchy = HcatHierarchy.from_classes(("3301010101", "3301010102", "3302000000"))
    root = np.zeros(3, dtype=np.int32)
    leaf = np.array(hierarchy.leaf_indices[:3])
    assert _is_legal_descendant(hierarchy, root, leaf).all()
    # Sibling leaf is not a descendant of another leaf.
    a = np.array([hierarchy.leaf_indices[0]])
    b = np.array([hierarchy.leaf_indices[1]])
    assert not _is_legal_descendant(hierarchy, a, b)[0]


def test_hcat_rollout_never_jumps_branch() -> None:
    hierarchy = HcatHierarchy.from_classes(("3301010101", "3301010102", "3302000000"))
    posterior = np.array(
        [
            [[0.6, 0.3, 0.1], [0.55, 0.35, 0.1], [0.7, 0.2, 0.1]],
            [[0.2, 0.2, 0.6], [0.2, 0.2, 0.6], [0.15, 0.15, 0.7]],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 2])
    fit = fit_hcat_tree_time(
        hierarchy, posterior, labels, waiting_cost=0.01, risk_target=0.2, n_bins=8
    )
    trajectory = rollout_hcat_tree_time(hierarchy, posterior, fit)
    depth = hierarchy.depths
    for row in trajectory:
        for earlier, later in zip(row[:-1], row[1:]):
            assert depth[later] >= depth[earlier] or later == earlier
            assert _is_legal_descendant(
                hierarchy, np.array([earlier]), np.array([later])
            )[0]
