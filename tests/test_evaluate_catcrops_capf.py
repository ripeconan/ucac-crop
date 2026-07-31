from __future__ import annotations

import numpy as np

from ptcr.confusion_tree import FlatLabelTree
from ptcr.evaluate_catcrops_capf import (
    capf_trajectory_grid,
    lca_lookup,
    power_aware_risk_margin,
)


def _tree() -> FlatLabelTree:
    # ROOT(0) -> group(1), leaf2(4); group(1) -> leaf0(2), leaf1(3)
    return FlatLabelTree(
        n_classes=3,
        n_nodes=5,
        parent=np.asarray([-1, 0, 1, 1, 0]),
        children=((1, 4), (2, 3), (), (), ()),
        descendants=np.asarray(
            [
                [1, 1, 1],
                [1, 1, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=bool,
        ),
        information_coverage=np.asarray([0.0, 0.4, 1.0, 1.0, 1.0]),
        leaf_indices=np.asarray([2, 3, 4]),
    )


def test_lca_lookup_handles_siblings_and_ancestors() -> None:
    lookup = lca_lookup(_tree().parent)

    assert lookup[2, 3] == 1
    assert lookup[1, 2] == 1
    assert lookup[2, 4] == 0
    assert np.array_equal(lookup, lookup.T)


def test_capf_uses_confident_deeper_compatible_node() -> None:
    tree = _tree()
    posterior = np.asarray([[[0.8, 0.1, 0.1]]], dtype=np.float32)
    policy = np.asarray([[2]])
    hsc = np.asarray([[1]])

    nodes, params = capf_trajectory_grid(
        tree, posterior, policy, hsc,
        tau_grid=np.asarray([0.7, 0.9]), persistence_grid=(1,)
    )

    assert params == [
        {"tau": 0.7, "persistence": 1},
        {"tau": 0.9, "persistence": 1},
    ]
    assert nodes[0, 0, 0] == 2
    assert nodes[1, 0, 0] == 1


def test_capf_disagreement_backs_off_and_persistence_is_causal() -> None:
    tree = _tree()
    posterior = np.asarray(
        [[[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.8, 0.1, 0.1]]],
        dtype=np.float32,
    )
    policy = np.asarray([[2, 2, 2]])
    hsc = np.asarray([[1, 3, 3]])

    nodes, _ = capf_trajectory_grid(
        tree, posterior, policy, hsc,
        tau_grid=np.asarray([0.7]), persistence_grid=(1, 2)
    )

    # k=1 descends to leaf0 immediately and cannot retract after disagreement.
    assert np.array_equal(nodes[0, 0], [2, 2, 2])
    # k=2 waits, then publishes only the persistent common group.
    assert np.array_equal(nodes[1, 0], [0, 1, 1])


def test_capf_never_switches_to_an_incompatible_branch() -> None:
    tree = _tree()
    posterior = np.asarray(
        [[[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]], dtype=np.float32
    )
    policy = np.asarray([[2, 4]])
    hsc = np.asarray([[2, 4]])

    nodes, _ = capf_trajectory_grid(
        tree, posterior, policy, hsc,
        tau_grid=np.asarray([0.7]), persistence_grid=(1,)
    )

    assert np.array_equal(nodes[0, 0], [2, 2])


def test_power_aware_prefix_margin_is_stricter_and_matches_certificate_boundary() -> None:
    offline = power_aware_risk_margin(False)
    prefix = power_aware_risk_margin(True)

    assert np.isclose(offline, 0.1 - np.sqrt(np.log(20.0) / 7000.0))
    assert np.isclose(prefix, 0.1 - np.sqrt(np.log(240.0) / 7000.0))
    assert prefix < offline < 0.08
