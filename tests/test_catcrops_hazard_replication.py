"""Synthetic checks for the frozen CatCrops hazard replication protocol."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ptcr.actionability_probe import build_geometry
from ptcr.catcrops_hazard_replication import (
    REGION_NAMES,
    _cluster_bootstrap,
    _cluster_point,
    _predict_saved_probe,
    _replication_gate,
    build_controller_features,
    build_epistemic_features,
    evaluate_target,
    fit_source,
    history_posterior,
    load_aligned_exports,
    role_masks,
    route_permanent_release,
    select_history_lambda,
    train_transition_prior,
)
from ptcr.confusion_tree import FlatLabelTree, save_tree_artifact, tree_fingerprint
from ptcr.export_catcrops_hazard_logits import sha256_file


def tiny_tree() -> FlatLabelTree:
    # ROOT -> {group01, group2} -> three leaves.
    parent = np.asarray([-1, 0, 0, 1, 1, 2], dtype=np.int32)
    descendants = np.asarray([
        [1, 1, 1],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ], dtype=bool)
    return FlatLabelTree(
        n_classes=3,
        n_nodes=6,
        parent=parent,
        children=((1, 2), (3, 4), (5,), (), (), ()),
        descendants=descendants,
        information_coverage=np.asarray([0.0, 0.37, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        leaf_indices=np.asarray([3, 4, 5], dtype=np.int32),
    )


def test_packed_region_names_follow_pack_manifest_encoding() -> None:
    assert REGION_NAMES == {0: "baixter", 1: "lleida"}


def test_transition_prior_uses_only_train_and_known_one_based_previous() -> None:
    previous = np.asarray([1, 1, 0, 1, 2], dtype=np.int64)
    labels = np.asarray([0, 1, 2, 2, 2], dtype=np.int64)
    roles = np.asarray(["train", "train", "train", "selection", "evaluation"])
    transition = train_transition_prior(previous, labels, roles, classes=3)
    # For previous class 1, only train labels 0 and 1 count.  The selection
    # label 2 must not contaminate the prior; unknown previous is ignored.
    assert np.isclose(transition[0, 0], transition[0, 1])
    assert transition[0, 0] > transition[0, 2]
    assert np.allclose(transition.sum(axis=1), 1.0)


def test_unknown_previous_leaves_history_posterior_unchanged() -> None:
    current = np.asarray([
        [[0.2, 0.3, 0.5], [0.4, 0.3, 0.3]],
        [[0.2, 0.3, 0.5], [0.4, 0.3, 0.3]],
    ], dtype=np.float32)
    transition = np.asarray([
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
    ], dtype=np.float32)
    history = history_posterior(current, np.asarray([0, 1]), transition, 1.0)
    assert np.allclose(history[0], current[0])
    assert not np.allclose(history[1], current[1])
    assert np.allclose(history.sum(axis=-1), 1.0)


def test_lambda_selection_uses_only_calibration_rows() -> None:
    current = np.full((3, 2, 3), 1 / 3, dtype=np.float32)
    labels = np.asarray([0, 1, 2])
    previous = np.asarray([1, 2, 3])
    transition = np.eye(3, dtype=np.float32) * 0.98 + (0.02 / 3)
    calibration = np.asarray([True, True, False])
    first = select_history_lambda(current, labels, previous, calibration, transition)
    changed = labels.copy()
    changed[~calibration] = 0
    second = select_history_lambda(current, changed, previous, calibration, transition)
    assert first == second
    assert first["lambda_star"] > 0


def test_epistemic_unknown_does_not_alias_class_zero() -> None:
    members = np.asarray([
        [[[0.9, 0.1, 0.0]]],
        [[[0.1, 0.9, 0.0]]],
    ], dtype=np.float32)
    features = build_epistemic_features(members, members, np.asarray([0]))
    assert features.shape[-1] == 8
    assert features[0, 0, -1] == 0.0
    assert features[0, 0, 0] > 0.0


def test_controller_features_are_prefix_causal() -> None:
    rng = np.random.default_rng(4)
    # [members, parcels, cutoffs, classes]
    members = rng.dirichlet(np.ones(3), size=(2, 1, 3)).astype(np.float32)
    previous = np.asarray([1])
    tree = tiny_tree()
    _, _, single, dual = build_controller_features(members, members, previous, tree)
    changed = members.copy()
    changed[:, 0, 2, :] = np.asarray([[0.01, 0.01, 0.98], [0.98, 0.01, 0.01]])
    _, _, changed_single, changed_dual = build_controller_features(
        changed, changed, previous, tree
    )
    assert np.allclose(single[:, :2], changed_single[:, :2])
    assert np.allclose(dual[:, :2], changed_dual[:, :2])


def test_permanent_release_is_label_free_and_persists() -> None:
    tree = tiny_tree()
    geo = build_geometry(tree)
    history = np.asarray([[0, 1, 3]], dtype=np.int64)
    current = np.asarray([[0, 2, 5]], dtype=np.int64)
    mask = np.asarray([[False, True, False]])
    trajectory, released = route_permanent_release(history, current, mask, geo)
    assert trajectory.tolist() == [[0, 2, 5]]
    assert released.tolist() == [True]


def test_source_role_masks_reject_target_and_are_disjoint() -> None:
    fit, calibration = role_masks(
        np.asarray(["train", "evaluation", "selection", "train"])
    )
    assert fit.tolist() == [True, True, False, True]
    assert calibration.tolist() == [False, False, True, False]
    assert not np.any(fit & calibration)
    with pytest.raises(ValueError, match="forbidden"):
        role_masks(np.asarray(["train", "selection", "target"]))


def _write_export(root: Path, seed: int, *, shifted: bool = False) -> Path:
    directory = root / f"seed{seed}"
    directory.mkdir()
    labels = np.asarray([0, 1], dtype=np.int16)
    if shifted:
        labels = labels[::-1]
    cache_path = directory / "prefix_logits.npz"
    np.savez_compressed(
        cache_path,
        logits=np.zeros((2, 12, 2), dtype=np.float16),
        labels=labels,
        previous_class=np.asarray([0, 1], dtype=np.int16),
        roles=np.asarray(["train", "selection"]),
        regions=np.asarray([1, 2], dtype=np.int16),
        parcel_ids=np.asarray([10, 20], dtype=np.int64),
        raw_indices=np.asarray([2, 3], dtype=np.int64),
        raw_labels=np.asarray([5, 6], dtype=np.int32),
        classes=np.asarray([5, 6], dtype=np.int32),
        cutoff_days=np.arange(12, dtype=np.int16),
    )
    (directory / "metadata.json").write_text(json.dumps({
        "scope": "source", "seed": seed, "cache_sha256": sha256_file(cache_path),
    }))
    (directory / "_SUCCESS").write_text("ok\n")
    return directory


def test_seed_exports_must_be_exactly_aligned(tmp_path: Path) -> None:
    paths = [_write_export(tmp_path, seed) for seed in (0, 7, 42)]
    caches, reference, _ = load_aligned_exports(paths, "source")
    assert set(caches) == {0, 7, 42}
    assert reference["labels"].tolist() == [0, 1]
    bad_root = tmp_path / "bad"
    bad_root.mkdir()
    bad = [_write_export(bad_root, seed, shifted=seed == 42) for seed in (0, 7, 42)]
    with pytest.raises(AssertionError, match="labels"):
        load_aligned_exports(bad, "source")


def test_cluster_bootstrap_resamples_clusters_and_is_deterministic() -> None:
    values = np.asarray([1.0, 1.0, 3.0])
    clusters = np.asarray(["a", "a", "b"])
    first = _cluster_bootstrap(values, clusters)
    second = _cluster_bootstrap(values, clusters)
    assert first == second
    assert first["parcel_mean"] == pytest.approx(5 / 3)
    assert first["equal_cluster_mean"] == pytest.approx(2.0)
    assert first["n_clusters"] == 2


def test_large_unique_cluster_point_summary_is_vectorized_and_exact() -> None:
    # Mirrors the primary target's all-unique exclude-same-ID structure at a
    # size large enough to expose an accidental O(N^2) implementation.
    n = 50_000
    values = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    clusters = np.arange(n, dtype=np.int64).astype(str)
    result = _cluster_point(values, clusters)
    assert result["n_clusters"] == n
    assert result["parcel_mean"] == pytest.approx(values.mean())
    assert result["equal_cluster_mean"] == pytest.approx(values.mean())
    assert result["ci_status"] == "not_computed_secondary_point_estimate"


def test_constant_saved_probe_is_well_defined() -> None:
    features = np.zeros((2, 3, 4), dtype=np.float32)
    state = {"kind": "constant", "score": torch.tensor(0.25)}
    scores = _predict_saved_probe(state, features, torch.device("cpu"))
    assert scores.shape == (2, 3)
    assert np.allclose(scores, 0.25)


def test_replication_gate_requires_every_frozen_guardrail() -> None:
    primary = {
        "aucst_delta": 0.006,
        "wrong_delta": 0.001,
        "aucst_cluster_bootstrap": {"ci95_low": 0.001},
        "strata": {
            "previous_same": {"aucst_delta": -0.001},
            "previous_differs": {"aucst_delta": 0.02},
        },
    }
    oracle = {"aucst_delta": 0.02}
    sensitivities = {name: {"aucst_delta": 0.001} for name in (
        "seed0", "seed7", "seed42", "loo0", "loo7", "loo42"
    )}
    assert _replication_gate(primary, oracle, sensitivities)["paper_positive_replication"]
    sensitivities["seed7"]["aucst_delta"] = -1e-4
    assert not _replication_gate(primary, oracle, sensitivities)[
        "paper_positive_replication"
    ]


def _write_formal_export(
    root: Path,
    seed: int,
    scope: str,
    labels: np.ndarray,
    roles: np.ndarray,
) -> Path:
    directory = root / f"{scope}_seed{seed}"
    directory.mkdir(parents=True)
    n = len(labels)
    logits = np.zeros((n, 12, 3), dtype=np.float32)
    for row, label in enumerate(labels):
        logits[row, 5:, int(label)] = 5.0 + seed / 100.0
    cache_path = directory / "prefix_logits.npz"
    np.savez_compressed(
        cache_path,
        logits=logits.astype(np.float16),
        labels=labels.astype(np.int16),
        previous_class=(labels + 1).astype(np.int16),
        roles=np.asarray(roles),
        regions=(np.arange(n) % 2 + 1).astype(np.int16),
        parcel_ids=(1000 + np.arange(n)).astype(np.int64),
        raw_indices=np.arange(n, dtype=np.int64),
        raw_labels=labels.astype(np.int32),
        classes=np.asarray([0, 1, 2], dtype=np.int32),
        cutoff_days=np.arange(12, dtype=np.int16),
    )
    metadata = {
        "scope": scope,
        "seed": seed,
        "cache_sha256": sha256_file(cache_path),
        "target_data_read": scope == "target",
        "target_mode": "exclude_same_id" if scope == "target" else "not_applicable",
        "provenance": {"checkpoint_sha256": f"synthetic-{seed}"},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "_SUCCESS").write_text("ok\n")
    return directory


def test_source_freeze_then_target_evaluation_are_physically_separate(tmp_path: Path) -> None:
    tree = tiny_tree()
    tree_path = tmp_path / "tree.npz"
    save_tree_artifact(tree_path, tree, {"tree_fingerprint": tree_fingerprint(tree)})
    source_labels = np.arange(36, dtype=np.int64) % 3
    source_roles = np.asarray(["train"] * 18 + ["selection"] * 9 + ["evaluation"] * 9)
    source_exports = [
        _write_formal_export(tmp_path, seed, "source", source_labels, source_roles)
        for seed in (0, 7, 42)
    ]
    frozen_dir = tmp_path / "frozen"
    frozen = fit_source(source_exports, tree_path, frozen_dir, device="cpu")
    assert frozen["provenance"]["target_data_read"] is False
    assert (frozen_dir / "_SUCCESS").is_file()

    target_labels = np.arange(30, dtype=np.int64) % 3
    target_exports = [
        _write_formal_export(
            tmp_path, seed, "target", target_labels, np.asarray(["target"] * 30)
        )
        for seed in (0, 7, 42)
    ]
    target_dir = tmp_path / "target_result"
    result = evaluate_target(
        target_exports, frozen_dir, tree_path, target_dir, device="cpu"
    )
    assert result["provenance"]["target_used_for_hsc_or_veto_threshold_selection"] is False
    assert result["n_target"] == 30
    assert (target_dir / "_SUCCESS").is_file()
