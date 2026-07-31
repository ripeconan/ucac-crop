"""Causal-feature and rollout checks for SBLPA."""

from __future__ import annotations

import numpy as np
import torch

from ptcr.actionability_probe import build_geometry
from ptcr.branch_local_prior_controller import (
    FEATURE_NAMES,
    branch_local_action_advantages,
    branch_conditioned_evidence_sequences,
    build_risk_training_rows,
    candidate_features,
    evidence_sequence,
    fit_evidence_risk_model,
    group_folds,
    paired_group_bootstrap_ci,
    predict_evidence_risk,
    rollout_controller,
    select_controller_threshold,
    simultaneous_group_bootstrap_bounds,
    temporal_context,
)
from ptcr.confusion_tree import FlatLabelTree
from ptcr.rich_action_oracle import CandidateTables, OracleResult, solve_rich_action_oracles


def tiny_tree() -> FlatLabelTree:
    parent = np.asarray([-1, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    descendants = np.asarray([
        [1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1],
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
    ], dtype=bool)
    return FlatLabelTree(
        n_classes=4, n_nodes=7, parent=parent,
        children=((1, 2), (3, 4), (5, 6), (), (), (), ()),
        descendants=descendants,
        information_coverage=np.asarray([0, .5, .5, 1, 1, 1, 1], dtype=np.float32),
        leaf_indices=np.asarray([3, 4, 5, 6], dtype=np.int32),
    )


def test_candidate_features_are_finite_and_label_free() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    history = np.asarray([[[.4, .3, .2, .1], [.3, .4, .2, .1]]], dtype=np.float32)
    current = np.asarray([[[.5, .2, .2, .1], [.6, .1, .2, .1]]], dtype=np.float32)
    context = temporal_context(history, current)
    values = candidate_features(
        history[:, 1], current[:, 1], np.asarray([0]), np.asarray([1]),
        np.asarray([.5]), np.asarray([True]), np.asarray([1]), context[:, 1], geo,
    )
    assert values.shape == (1, len(FEATURE_NAMES))
    assert np.isfinite(values).all()


def test_group_folds_keep_groups_together() -> None:
    groups = np.asarray(["a", "a", "b", "b", "c", "d", "e", "f"])
    folds = group_folds(groups)
    assert folds[0] == folds[1] and folds[2] == folds[3]
    assert set(folds.tolist()) == set(range(5))


def test_paired_group_bootstrap_uses_cluster_units() -> None:
    values = np.asarray([1.0, 1.0, -1.0, -1.0])
    groups = np.asarray(["north", "north", "south", "south"])
    result = paired_group_bootstrap_ci(values, groups, replicates=200, seed=3)
    assert result["estimate"] == 0.0
    assert result["effective_groups"] == 2
    assert result["ci95"][0] <= 0 <= result["ci95"][1]


def test_simultaneous_group_bootstrap_bounds_cover_fixed_policies() -> None:
    values = np.asarray([
        [0.01, -0.02, 0.03],
        [0.01, -0.02, 0.03],
        [-0.01, 0.02, -0.03],
        [-0.01, 0.02, -0.03],
    ])
    groups = np.asarray(["north", "north", "south", "south"])
    result = simultaneous_group_bootstrap_bounds(
        values, groups, replicates=200, seed=3,
    )
    assert result["effective_groups"] == 2
    assert np.asarray(result["lower"]).shape == (3,)
    assert np.asarray(result["upper"]).shape == (3,)
    assert np.all(np.asarray(result["lower"]) <= result["estimate"])
    assert np.all(np.asarray(result["upper"]) >= result["estimate"])


def test_no_safe_defer_threshold_falls_back_to_exact_history() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    global_nodes = np.asarray([[[1, 3]]], dtype=np.int32)
    global_positions = np.asarray([[[1, 2]]], dtype=np.int16)
    branch_nodes = np.broadcast_to(
        global_nodes[:, :, :, None], (1, 1, 2, 3),
    ).copy()
    branch_positions = np.broadcast_to(
        global_positions[:, :, :, None], (1, 1, 2, 3),
    ).copy()
    tables = CandidateTables(
        alphas=np.asarray([1.0]),
        path_nodes=np.asarray([[0, 1, 3]], dtype=np.int32),
        path_information=np.asarray([[0.0, 0.5, 1.0]]),
        path_lengths=np.asarray([3], dtype=np.int16),
        global_nodes=global_nodes,
        global_positions=global_positions,
        branch_nodes=branch_nodes,
        branch_positions=branch_positions,
    )
    scores = np.full((1, 2, 3, 2), np.inf, dtype=np.float32)
    scores[0, 0, 0, 0] = 1.0
    scores[0, 1, 1, 0] = 1.0
    result = select_controller_threshold(
        scores, tables, np.asarray([0]), np.asarray([1]), geo,
        "defer_only", decision_rule="deepest", groups=np.asarray(["p"]),
        safety_bootstrap_replicates=20,
    )
    assert result["reason"] == "no_certified_defer_threshold_use_exact_history_reference"
    assert result["chosen"]["threshold"] == 1.0
    assert result["chosen"]["aucst_delta"] == 0.0
    assert result["chosen"]["mean_wrong_delta"] == 0.0

    values = np.zeros_like(scores)
    residual = select_controller_threshold(
        scores, tables, np.asarray([0]), np.asarray([1]), geo,
        "branch_local", base_threshold=1.0, decision_rule="risk_value",
        values=values, groups=np.asarray(["p"]),
        safety_bootstrap_replicates=20,
    )
    assert residual["chosen"]["threshold"] == -1.0
    assert residual["chosen"]["mean_wrong_simultaneous_upper"] == 0.0
    assert residual["chosen"]["stable_aucst_simultaneous_lower"] == 0.0


def test_forced_hold_precedes_candidate_action() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    global_nodes = np.asarray([[[1, 3]]], dtype=np.int32)
    global_positions = np.asarray([[[1, 2]]], dtype=np.int16)
    branch_nodes = np.broadcast_to(
        global_nodes[:, :, :, None], (1, 1, 2, 3),
    ).copy()
    branch_positions = np.broadcast_to(
        global_positions[:, :, :, None], (1, 1, 2, 3),
    ).copy()
    tables = CandidateTables(
        alphas=np.asarray([1.0]),
        path_nodes=np.asarray([[0, 1, 3]], dtype=np.int32),
        path_information=np.asarray([[0.0, 0.5, 1.0]]),
        path_lengths=np.asarray([3], dtype=np.int16),
        global_nodes=global_nodes,
        global_positions=global_positions,
        branch_nodes=branch_nodes,
        branch_positions=branch_positions,
    )
    scores = np.zeros((1, 2, 3, 2), dtype=np.float32)
    result = rollout_controller(
        scores,
        tables,
        np.asarray([0]),
        geo,
        threshold=1.0,
        family="defer_only",
        decision_rule="deepest",
        forced_hold_mask=np.asarray([[True, False]]),
    )
    assert result["trajectory"].tolist() == [[0, 3]]
    assert result["forced_hold_rate"] == 0.5


def test_wrong_path_continues_frozen_history_without_repair() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    # Label 0 follows root->1->3, while frozen history publishes root->2->5.
    global_nodes = np.asarray([[[2, 5]]], dtype=np.int32)
    global_positions = np.asarray([[[-1, -1]]], dtype=np.int16)
    branch_nodes = global_nodes[:, :, :, None].copy()
    branch_positions = global_positions[:, :, :, None].copy()
    tables = CandidateTables(
        alphas=np.asarray([1.0]),
        path_nodes=np.asarray([[0, 1, 3]], dtype=np.int32),
        path_information=np.asarray([[0.0, 0.5, 1.0]]),
        path_lengths=np.asarray([3], dtype=np.int16),
        global_nodes=global_nodes,
        global_positions=global_positions,
        branch_nodes=branch_nodes,
        branch_positions=branch_positions,
    )
    scores = np.full((1, 2, 3, 2), np.inf, dtype=np.float32)
    scores[0, 0, 0, 0] = 0.0
    result = rollout_controller(
        scores, tables, np.asarray([0]), geo, threshold=1.0,
        family="defer_only", decision_rule="deepest",
    )
    assert result["trajectory"].tolist() == [[2, 5]]
    assert result["metrics_per_parcel"]["ever_wrong"].tolist() == [True]

    values = np.zeros_like(scores)
    nested = rollout_controller(
        scores, tables, np.asarray([0]), geo, threshold=-1.0,
        family="branch_local", base_threshold=1.0,
        decision_rule="risk_value", values=values,
    )
    assert np.array_equal(nested["trajectory"], result["trajectory"])
    for key, expected in result["metrics_per_parcel"].items():
        assert np.array_equal(nested["metrics_per_parcel"][key], expected)


def test_evidence_gru_is_causal_and_trainable() -> None:
    rng = np.random.default_rng(7)
    history = rng.random((6, 3, 4), dtype=np.float32)
    history /= history.sum(axis=-1, keepdims=True)
    current = rng.random((6, 3, 4), dtype=np.float32)
    current /= current.sum(axis=-1, keepdims=True)
    sequences = evidence_sequence(history, current)
    features = rng.normal(size=(12, len(FEATURE_NAMES))).astype(np.float32)
    unsafe = np.asarray([0, 1] * 6, dtype=np.float32)
    samples = np.repeat(np.arange(6), 2).astype(np.int32)
    cutoffs = np.tile(np.asarray([0, 2]), 6).astype(np.int8)
    state = fit_evidence_risk_model(
        features, unsafe, sequences, samples, cutoffs,
        torch.device("cpu"), epochs=1, batch_size=4,
    )
    scores = predict_evidence_risk(
        state, features, sequences, samples, cutoffs, torch.device("cpu"), batch_size=4,
    )
    assert scores.shape == (12,)
    assert np.all((scores >= 0) & (scores <= 1))


def test_rollout_uses_only_low_risk_correct_actions() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    # One sample, two cutoffs, true path 0->1->3.  Alpha=1 global proposes
    # correct nodes; alpha=.75 proposes wrong siblings and receives high risk.
    k, n, t, d = 5, 1, 2, 3
    global_nodes = np.zeros((k, n, t), dtype=np.int32)
    global_nodes[0, 0] = [1, 3]
    global_nodes[1, 0] = [2, 4]
    branch_nodes = np.broadcast_to(
        global_nodes[:, :, :, None], (k, n, t, d)
    ).copy()
    tables = CandidateTables(
        alphas=np.asarray([1, .75, .5, .25, 0.], dtype=float),
        path_nodes=np.asarray([[0, 1, 3]], dtype=np.int32),
        path_information=np.asarray([[0, .5, 1]], dtype=float),
        path_lengths=np.asarray([3], dtype=np.int16),
        global_nodes=global_nodes,
        global_positions=np.full((k, n, t), -1, dtype=np.int16),
        branch_nodes=branch_nodes,
        branch_positions=np.full((k, n, t, d), -1, dtype=np.int16),
    )
    scores = np.full((n, t, d, 2 * k), np.inf, dtype=np.float32)
    scores[0, 0, 0, 0] = .01
    scores[0, 0, 0, 1] = .9
    scores[0, 1, 1, 0] = .01
    scores[0, 1, 1, 1] = .9
    result = rollout_controller(
        scores, tables, np.asarray([0]), geo, threshold=.05, family="global"
    )
    assert result["trajectory"].tolist() == [[1, 3]]
    assert not result["metrics_per_parcel"]["ever_wrong"].any()

    # No alternative is allowed, but the separately calibrated alpha=1
    # history-defer action remains available: rich policy nests the baseline.
    nested = rollout_controller(
        scores, tables, np.asarray([0]), geo, threshold=-1.0,
        family="branch_local", base_threshold=.05,
    )
    assert nested["trajectory"].tolist() == [[1, 3]]

    budgeted = rollout_controller(
        scores, tables, np.asarray([0]), geo, threshold=-1.0,
        family="branch_local", base_threshold=.05, decision_rule="risk_budget",
    )
    assert budgeted["trajectory"].tolist() == [[1, 3]]
    assert budgeted["max_cumulative_alternative_risk"] == 0.0


def test_dp_advantage_and_risk_value_policy_are_nontrivial() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    k, n, t, d = 5, 1, 2, 3
    global_nodes = np.zeros((k, n, t), dtype=np.int32)
    global_nodes[0, 0] = [1, 3]
    global_nodes[1, 0] = [3, 3]
    global_positions = np.full((k, n, t), -1, dtype=np.int16)
    global_positions[0, 0] = [1, 2]
    global_positions[1, 0] = [2, 2]
    branch_nodes = np.broadcast_to(
        global_nodes[:, :, :, None], (k, n, t, d)
    ).copy()
    branch_positions = np.broadcast_to(
        global_positions[:, :, :, None], (k, n, t, d)
    ).copy()
    tables = CandidateTables(
        alphas=np.asarray([1, .75, .5, .25, 0.], dtype=float),
        path_nodes=np.asarray([[0, 1, 3]], dtype=np.int32),
        path_information=np.asarray([[0, .5, 1]], dtype=float),
        path_lengths=np.asarray([3], dtype=np.int16),
        global_nodes=global_nodes,
        global_positions=global_positions,
        branch_nodes=branch_nodes,
        branch_positions=branch_positions,
    )
    advantage = branch_local_action_advantages(tables)
    assert advantage.shape == (n, t, d, 2 * k)
    assert np.isfinite(advantage[0, 0, 0, 0])
    assert advantage[0, 0, 0, 1] > advantage[0, 0, 0, 0]
    assert np.isnan(advantage[0, 0, 0, 2])

    risks = np.full((n, t, d, 2 * k), np.inf, dtype=np.float32)
    values = np.full_like(risks, np.nan)
    risks[0, 0, 0, 0] = .01
    risks[0, 0, 0, 1] = .01
    values[0, 0, 0, 0] = .01
    values[0, 0, 0, 1] = .20
    result = rollout_controller(
        risks, tables, np.asarray([0]), geo, threshold=.05,
        family="global", base_threshold=.05,
        decision_rule="risk_value", values=values,
    )
    assert result["trajectory"][0, 0] == 3
    assert not result["metrics_per_parcel"]["ever_wrong"].any()


def test_all_true_path_coverage_supersets_oracle_states() -> None:
    tree = tiny_tree()
    labels = np.asarray([0, 1, 2, 3, 0], dtype=np.int64)
    current = np.full((5, 2, 4), .05, dtype=np.float32)
    history = np.full_like(current, .05)
    for row, label in enumerate(labels):
        current[row, :, label] = .85
        history[row, :, label] = .70
        history[row, :, (label + 1) % 4] = .15
    current /= current.sum(axis=-1, keepdims=True)
    history /= history.sum(axis=-1, keepdims=True)
    solved = solve_rich_action_oracles(
        history, current, labels, tree, theta=.6, batch_size=8
    )
    tables = solved["candidate_tables"]
    oracle = solved["branch_local_attenuation"]
    assert isinstance(tables, CandidateTables)
    assert isinstance(oracle, OracleResult)
    groups = np.asarray(["a", "b", "c", "d", "e"])
    geo = build_geometry(tree)
    visited = build_risk_training_rows(
        history, current, labels, groups, tables, oracle, geo
    )
    covered = build_risk_training_rows(
        history, current, labels, groups, tables, oracle, geo,
        state_coverage="all_true_path",
    )
    reachable = build_risk_training_rows(
        history, current, labels, groups, tables, oracle, geo,
        state_coverage="reachable_true_path",
    )
    assert len(covered.features) >= len(visited.features)
    assert len(covered.features) >= len(reachable.features) >= len(visited.features)
    assert reachable.summary["state_coverage"] == "reachable_true_path"
    assert reachable.held_positions.shape == reachable.cutoffs.shape
    assert covered.summary["state_coverage"] == "all_true_path"
    assert np.array_equal(np.isfinite(covered.advantage), covered.unsafe == 0)

    branch_sequences = branch_conditioned_evidence_sequences(
        history, current, tables, geo
    )
    assert branch_sequences.shape[:3] == (
        len(labels), tables.path_nodes.shape[1], current.shape[1]
    )
    # Conditioning at a leaf leaves identical degenerate distributions for
    # history/current, hence no branch conflict or divergence.
    leaf_position = int(tables.path_lengths[0] - 1)
    assert np.allclose(branch_sequences[0, leaf_position, :, 6:9], 0.0)
