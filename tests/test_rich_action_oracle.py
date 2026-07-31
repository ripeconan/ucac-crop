"""Synthetic invariants for the frozen rich-action oracle."""

from __future__ import annotations

import numpy as np

from ptcr.actionability_probe import build_geometry
from ptcr.confusion_tree import FlatLabelTree
from ptcr.rich_action_oracle import (
    ALPHA_GRID,
    CandidateTables,
    _solve_family,
    geometric_prior_attenuation,
    solve_rich_action_oracles,
)


def tiny_tree() -> FlatLabelTree:
    # root -> A/B -> four leaves
    parent = np.asarray([-1, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    descendants = np.asarray([
        [1, 1, 1, 1],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=bool)
    return FlatLabelTree(
        n_classes=4,
        n_nodes=7,
        parent=parent,
        children=((1, 2), (3, 4), (5, 6), (), (), (), ()),
        descendants=descendants,
        information_coverage=np.asarray(
            [0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float32
        ),
        leaf_indices=np.asarray([3, 4, 5, 6], dtype=np.int32),
    )


def test_geometric_attenuation_is_prior_exponent_attenuation() -> None:
    current = np.asarray([[0.6, 0.3, 0.1]], dtype=np.float64)
    prior = np.asarray([[0.2, 0.5, 0.3]], dtype=np.float64)
    lam = 2.0
    history = current * prior**lam
    history /= history.sum(axis=1, keepdims=True)
    got = geometric_prior_attenuation(history, current, alpha=0.25)
    expected = current * prior ** (0.25 * lam)
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(got, expected, atol=1e-7)


def test_end_to_end_oracles_are_safe_irreversible_and_nested() -> None:
    tree = tiny_tree()
    # True class is leaf 0.  History becomes incorrectly confident in sibling
    # leaf 1; current remains on leaf 0.  The oracles must never publish leaf 1.
    history = np.asarray([[
        [0.38, 0.37, 0.13, 0.12],
        [0.25, 0.55, 0.10, 0.10],
        [0.20, 0.65, 0.08, 0.07],
    ]], dtype=np.float32)
    current = np.asarray([[
        [0.38, 0.37, 0.13, 0.12],
        [0.55, 0.25, 0.10, 0.10],
        [0.70, 0.15, 0.08, 0.07],
    ]], dtype=np.float32)
    labels = np.asarray([0], dtype=np.int64)
    outputs = solve_rich_action_oracles(history, current, labels, tree, theta=0.5)
    geo = build_geometry(tree)
    values = []
    for name in ("history_defer", "global_attenuation", "branch_local_attenuation"):
        result = outputs[name]
        assert np.all(geo["desc"][result.trajectory, labels[:, None]])
        assert np.all(np.diff(geo["depth"][result.trajectory], axis=1) >= 0)
        assert not result.metrics_per_parcel["ever_wrong"].any()
        values.append(float(result.metrics_per_parcel["aucst"].mean()))
    assert np.all(np.diff(values) >= -1e-10)


def test_dynamic_program_enforces_global_cap_and_branch_reset() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    # One synthetic true path root(0)->A(1)->leaf0(3), padded to D=3.
    paths = np.asarray([[0, 1, 3]], dtype=np.int32)
    info = np.asarray([[0.0, 0.5, 1.0]], dtype=np.float64)
    lengths = np.asarray([3], dtype=np.int16)
    k, n, cutoffs, depth = 5, 1, 3, 3
    global_nodes = np.zeros((k, n, cutoffs), dtype=np.int32)
    global_pos = np.full((k, n, cutoffs), -1, dtype=np.int16)
    branch_nodes = np.full((k, n, cutoffs, depth), -1, dtype=np.int32)
    branch_pos = np.full((k, n, cutoffs, depth), -1, dtype=np.int16)

    # At t0 only alpha=.5 can enter A.  At t1 only alpha=1 can enter the leaf.
    # A global non-increasing cap cannot return from .5 to 1.  A branch-local
    # policy resets after entering A and therefore can take the second action.
    global_pos[2, 0, 0] = 1
    global_nodes[:, 0, :] = 0
    global_nodes[2, 0, 0] = 1
    branch_pos[2, 0, 0, 0] = 1
    branch_pos[0, 0, 1, 1] = 2
    branch_nodes[2, 0, 0, 0] = 1
    branch_nodes[0, 0, 1, 1] = 3
    tables = CandidateTables(
        alphas=ALPHA_GRID,
        path_nodes=paths,
        path_information=info,
        path_lengths=lengths,
        global_nodes=global_nodes,
        global_positions=global_pos,
        branch_nodes=branch_nodes,
        branch_positions=branch_pos,
    )
    labels = np.asarray([0], dtype=np.int64)
    global_result = _solve_family(tables, labels, geo, "global_attenuation")
    branch_result = _solve_family(tables, labels, geo, "branch_local_attenuation")
    accepted_global_alpha = global_result.alpha_index[0]
    accepted_global_alpha = accepted_global_alpha[accepted_global_alpha >= 0]
    assert np.all(np.diff(accepted_global_alpha) >= 0)  # alpha-grid index only increases
    assert global_result.trajectory[0, -1] == 1
    assert branch_result.trajectory[0, -1] == 3
    assert branch_result.metrics_per_parcel["aucst"].mean() > (
        global_result.metrics_per_parcel["aucst"].mean()
    )
    assert branch_result.used_branch_local.any()
