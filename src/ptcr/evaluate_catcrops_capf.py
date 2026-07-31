"""Certified Agreement-Persistent Fusion for irreversible tree trajectories.

CAPF fuses a learned occupancy trajectory and dense HSC per parcel and prefix.
Agreement on a branch permits a confidence-gated deeper prediction; branch
disagreement backs off to the least common ancestor.  A causal LCA window
filters transient proposals, and the published state may only descend.
Adaptation and certification observations are disjoint.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.confusion_tree import tree_fingerprint
from ptcr.eval_catcrops_occupancy_ltt import _candidate_metrics, _load_source_tree
from ptcr.eval_occupancy_ltt import (
    DELTA,
    RHO,
    _file_sha256,
    _paired_bootstrap_mean_ci,
    _parcel_ids_hash,
    three_way_partition,
)
from ptcr.evaluate_catcrops_adapt_select_certify import (
    ADAPT_RISK_MARGIN,
    N_ADAPT,
    N_CERT,
    POLICY_GRID,
    SPLIT_SEED,
    _method_result,
    certify_frozen_choice,
    select_on_adaptation,
)
from ptcr.prefix_ltt_cache import prefix_loss_matrix
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    hsc_independent_grid,
)

CAPF_TAU_GRID = np.arange(0.50, 1.00, 0.01)
CAPF_PERSISTENCE_GRID = (1, 2, 3)
DEVELOPMENT_SEEDS = [0, 1, 2, 3, 4, 5, 7, 42]
PROSPECTIVE_SEEDS = [6, 8, 9, 10, 11]


def power_aware_risk_margin(prefix: bool) -> float:
    """Largest empirical risk with nonzero frozen Hoeffding certification power."""

    multiplicity = 12 if prefix else 1
    return float(
        RHO - np.sqrt(np.log(multiplicity / DELTA) / (2.0 * N_CERT))
    )


def lca_lookup(parent: np.ndarray) -> np.ndarray:
    """Return a node-by-node least-common-ancestor lookup table."""

    parent = np.asarray(parent, dtype=np.int64)
    if parent.ndim != 1 or len(parent) == 0:
        raise ValueError("parent must be a nonempty vector")
    roots = np.flatnonzero(parent < 0)
    if len(roots) != 1:
        raise ValueError("tree must contain exactly one root")
    ancestors: list[list[int]] = []
    for node in range(len(parent)):
        path = [node]
        current = node
        for _ in range(len(parent)):
            if parent[current] < 0:
                break
            current = int(parent[current])
            if current in path:
                raise ValueError("parent vector contains a cycle")
            path.append(current)
        else:
            raise ValueError("parent chain did not reach the root")
        ancestors.append(path)
    out = np.empty((len(parent), len(parent)), dtype=np.uint16)
    for left in range(len(parent)):
        left_set = set(ancestors[left])
        for right in range(len(parent)):
            out[left, right] = next(
                node for node in ancestors[right] if node in left_set
            )
    return out


def capf_trajectory_grid(
    hierarchy: Any,
    posteriors: np.ndarray,
    policy_trajectory: np.ndarray,
    hsc_trajectory: np.ndarray,
    *,
    tau_grid: np.ndarray = CAPF_TAU_GRID,
    persistence_grid: tuple[int, ...] = CAPF_PERSISTENCE_GRID,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    """Build causal irreversible CAPF trajectories for a frozen base pair."""

    posterior = np.asarray(posteriors, dtype=np.float32)
    policy = np.asarray(policy_trajectory, dtype=np.int64)
    hsc = np.asarray(hsc_trajectory, dtype=np.int64)
    taus = np.asarray(tau_grid, dtype=np.float64)
    if posterior.ndim != 3 or policy.shape != hsc.shape or policy.shape != posterior.shape[:2]:
        raise ValueError("posterior and base trajectories must align on parcel and cutoff")
    if posterior.shape[2] != hierarchy.n_classes:
        raise ValueError("posterior class count differs from hierarchy")
    if taus.ndim != 1 or len(taus) == 0 or np.any((taus <= 0.0) | (taus > 1.0)):
        raise ValueError("tau grid must be a nonempty vector in (0, 1]")
    if not persistence_grid or any(value <= 0 for value in persistence_grid):
        raise ValueError("persistence windows must be positive")

    lookup = lca_lookup(hierarchy.parent)
    root = int(np.flatnonzero(np.asarray(hierarchy.parent) < 0)[0])
    depths = np.asarray(hierarchy.depths)
    common = lookup[policy, hsc].astype(np.int64)
    compatible = (common == policy) | (common == hsc)
    deeper = np.where(depths[policy] >= depths[hsc], policy, hsc)
    node_mass = posterior @ np.asarray(hierarchy.descendants, dtype=np.float32).T
    node_mass[:, :, root] = 1.0
    deeper_mass = np.take_along_axis(node_mass, deeper[:, :, None], axis=2)[:, :, 0]

    candidates = len(taus) * len(persistence_grid)
    trajectories = np.empty((candidates, *policy.shape), dtype=np.uint16)
    parameters: list[dict[str, float | int]] = []
    candidate = 0
    for tau in taus:
        raw = np.where(compatible & (deeper_mass >= tau), deeper, common).astype(
            np.uint16, copy=False
        )
        for persistence in persistence_grid:
            current = np.full(policy.shape[0], root, dtype=np.uint16)
            trajectory = np.empty_like(raw, dtype=np.uint16)
            for cutoff in range(policy.shape[1]):
                if cutoff + 1 < persistence:
                    stable = np.full(policy.shape[0], root, dtype=np.uint16)
                else:
                    stable = raw[:, cutoff].copy()
                    for lag in range(1, persistence):
                        stable = lookup[stable, raw[:, cutoff - lag]]
                can_descend = lookup[current, stable] == current
                current = np.where(can_descend, stable, current).astype(
                    np.uint16, copy=False
                )
                trajectory[:, cutoff] = current
            trajectories[candidate] = trajectory
            parameters.append({"tau": float(tau), "persistence": persistence})
            candidate += 1
    return trajectories, parameters


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _root_values(n_test: int) -> np.ndarray:
    return np.zeros(n_test, dtype=np.float64)


def _selected_base(
    utility: np.ndarray,
    loss: np.ndarray,
    adapt_idx: np.ndarray,
) -> tuple[int | None, np.ndarray, np.ndarray]:
    return select_on_adaptation(utility, loss, adapt_idx)


def _method_result_with_margin(
    *,
    parameters: list[float],
    utility: np.ndarray,
    loss: np.ndarray,
    adapt_idx: np.ndarray,
    cert_idx: np.ndarray,
    test_idx: np.ndarray,
    risk_margin: float,
) -> tuple[dict[str, Any], np.ndarray]:
    selected, adapt_utility, adapt_risk = select_on_adaptation(
        utility, loss, adapt_idx, risk_margin=risk_margin
    )
    certificate = certify_frozen_choice(loss, selected, cert_idx)
    deployed = selected if certificate["certified"] else None
    if deployed is None:
        test_values = _root_values(len(test_idx))
        test_risk: float | list[float] = (
            0.0 if loss.ndim == 2 else np.zeros(loss.shape[2]).tolist()
        )
    else:
        test_values = utility[deployed, test_idx].astype(np.float64)
        test_risk = np.asarray(loss[deployed, test_idx].mean(axis=0)).tolist()
    feasible = (
        adapt_risk <= risk_margin
        if adapt_risk.ndim == 1
        else np.all(adapt_risk <= risk_margin, axis=1)
    )
    return {
        "adaptation_risk_margin": risk_margin,
        "adaptation_selected": (
            "ROOT_fallback_no_feasible_candidate"
            if selected is None
            else float(parameters[selected])
        ),
        "adaptation_selected_index": selected,
        "adaptation_feasible_candidates": int(feasible.sum()),
        "adaptation_selected_utility": (
            None if selected is None else float(adapt_utility[selected])
        ),
        "adaptation_selected_risk": (
            None if selected is None else np.asarray(adapt_risk[selected]).tolist()
        ),
        "certificate": certificate,
        "deployed": "ROOT_fallback" if deployed is None else float(parameters[deployed]),
        "test_aucst": float(test_values.mean()),
        "test_risk": test_risk,
    }, test_values


def _capf_method_with_labels(
    *,
    hierarchy: Any,
    labels: np.ndarray,
    posteriors: np.ndarray,
    policy_nodes: np.ndarray,
    policy_aucst: np.ndarray,
    policy_loss: np.ndarray,
    dense_nodes: np.ndarray,
    dense_aucst: np.ndarray,
    dense_loss: np.ndarray,
    adapt_idx: np.ndarray,
    cert_idx: np.ndarray,
    test_idx: np.ndarray,
    prefix: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    policy_selected, policy_adapt_utility, policy_adapt_risk = _selected_base(
        policy_aucst, policy_loss, adapt_idx
    )
    dense_selected, dense_adapt_utility, dense_adapt_risk = _selected_base(
        dense_aucst, dense_loss, adapt_idx
    )
    root = int(np.flatnonzero(np.asarray(hierarchy.parent) < 0)[0])
    policy_base = (
        np.full((len(labels), posteriors.shape[1]), root, dtype=np.uint16)
        if policy_selected is None
        else policy_nodes[policy_selected]
    )
    dense_base = (
        np.full_like(policy_base, root)
        if dense_selected is None
        else dense_nodes[dense_selected]
    )
    capf_nodes, capf_parameters = capf_trajectory_grid(
        hierarchy, posteriors, policy_base, dense_base
    )
    capf_aucst, capf_wrong = _candidate_metrics(hierarchy, capf_nodes, labels)
    capf_loss = (
        prefix_loss_matrix(hierarchy, capf_nodes, labels) if prefix else capf_wrong
    )
    capf_selected, capf_adapt_utility, capf_adapt_risk = select_on_adaptation(
        capf_aucst, capf_loss, adapt_idx
    )

    adjusted_delta = DELTA / 2.0
    capf_certificate = certify_frozen_choice(
        capf_loss, capf_selected, cert_idx, delta=adjusted_delta
    )
    dense_certificate = certify_frozen_choice(
        dense_loss, dense_selected, cert_idx, delta=adjusted_delta
    )
    certified: list[tuple[str, float]] = []
    if capf_selected is not None and capf_certificate["certified"]:
        certified.append(("CAPF", float(capf_adapt_utility[capf_selected])))
    if dense_selected is not None and dense_certificate["certified"]:
        certified.append(("dense_HSC_fallback", float(dense_adapt_utility[dense_selected])))
    # Sort by utility, then prefer CAPF only for a strict utility improvement;
    # the dense fallback wins exact ties.
    deployed = "ROOT_fallback"
    if certified:
        deployed = max(
            certified,
            key=lambda item: (item[1], item[0] == "dense_HSC_fallback"),
        )[0]

    if deployed == "CAPF":
        test_values = capf_aucst[capf_selected, test_idx].astype(np.float64)
        test_risk = np.asarray(capf_loss[capf_selected, test_idx].mean(axis=0)).tolist()
    elif deployed == "dense_HSC_fallback":
        test_values = dense_aucst[dense_selected, test_idx].astype(np.float64)
        test_risk = np.asarray(dense_loss[dense_selected, test_idx].mean(axis=0)).tolist()
    else:
        test_values = _root_values(len(test_idx))
        test_risk = 0.0 if not prefix else np.zeros(posteriors.shape[1]).tolist()

    result = {
        "base_policy": {
            "selected": None if policy_selected is None else float(POLICY_GRID[policy_selected]),
            "adaptation_utility": (
                None if policy_selected is None else float(policy_adapt_utility[policy_selected])
            ),
            "adaptation_risk": (
                None if policy_selected is None else np.asarray(policy_adapt_risk[policy_selected]).tolist()
            ),
        },
        "base_dense_hsc": {
            "selected": (
                None if dense_selected is None else float(DENSE_HSC_GRID[dense_selected])
            ),
            "adaptation_utility": (
                None if dense_selected is None else float(dense_adapt_utility[dense_selected])
            ),
            "adaptation_risk": (
                None if dense_selected is None else np.asarray(dense_adapt_risk[dense_selected]).tolist()
            ),
        },
        "capf": {
            "selected": (
                None if capf_selected is None else capf_parameters[capf_selected]
            ),
            "adaptation_feasible_candidates": int(
                np.sum(
                    capf_adapt_risk <= ADAPT_RISK_MARGIN
                    if capf_adapt_risk.ndim == 1
                    else np.all(capf_adapt_risk <= ADAPT_RISK_MARGIN, axis=1)
                )
            ),
            "adaptation_utility": (
                None if capf_selected is None else float(capf_adapt_utility[capf_selected])
            ),
            "adaptation_risk": (
                None if capf_selected is None else np.asarray(capf_adapt_risk[capf_selected]).tolist()
            ),
            "certificate": capf_certificate,
        },
        "dense_hsc_fallback_certificate": dense_certificate,
        "familywise_multiplicity": 24 if prefix else 2,
        "deployed_expert": deployed,
        "test_aucst": float(test_values.mean()),
        "test_risk": test_risk,
    }
    return result, test_values


def _pac_capf_method_with_labels(
    *,
    hierarchy: Any,
    labels: np.ndarray,
    posteriors: np.ndarray,
    policy_nodes: np.ndarray,
    policy_aucst: np.ndarray,
    policy_loss: np.ndarray,
    dense_nodes: np.ndarray,
    dense_aucst: np.ndarray,
    dense_loss: np.ndarray,
    adapt_idx: np.ndarray,
    cert_idx: np.ndarray,
    test_idx: np.ndarray,
    prefix: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    risk_margin = power_aware_risk_margin(prefix)
    policy_selected, policy_adapt_utility, policy_adapt_risk = select_on_adaptation(
        policy_aucst, policy_loss, adapt_idx, risk_margin=risk_margin
    )
    dense_selected, dense_adapt_utility, dense_adapt_risk = select_on_adaptation(
        dense_aucst, dense_loss, adapt_idx, risk_margin=risk_margin
    )
    root = int(np.flatnonzero(np.asarray(hierarchy.parent) < 0)[0])
    root_nodes = np.full((len(labels), posteriors.shape[1]), root, dtype=np.uint16)
    policy_base = root_nodes if policy_selected is None else policy_nodes[policy_selected]
    dense_base = root_nodes if dense_selected is None else dense_nodes[dense_selected]
    capf_nodes, capf_parameters = capf_trajectory_grid(
        hierarchy, posteriors, policy_base, dense_base
    )
    capf_aucst, capf_wrong = _candidate_metrics(hierarchy, capf_nodes, labels)
    capf_loss = (
        prefix_loss_matrix(hierarchy, capf_nodes, labels) if prefix else capf_wrong
    )

    # Dense HSC is a degenerate member of one structured deployment family.
    # Adaptation freezes exactly one member, so certification tests one final
    # deployment rather than splitting alpha across a post-hoc fallback.
    dense_family_aucst = (
        np.zeros((1, len(labels)), dtype=np.float32)
        if dense_selected is None
        else dense_aucst[dense_selected : dense_selected + 1]
    )
    dense_family_loss = (
        np.zeros((1, len(labels), dense_loss.shape[2]), dtype=np.float32)
        if dense_selected is None and dense_loss.ndim == 3
        else (
            np.zeros((1, len(labels)), dtype=np.float32)
            if dense_selected is None
            else dense_loss[dense_selected : dense_selected + 1]
        )
    )
    family_aucst = np.concatenate((dense_family_aucst, capf_aucst), axis=0)
    family_loss = np.concatenate((dense_family_loss, capf_loss), axis=0)
    family_parameters: list[dict[str, Any]] = [
        {
            "kind": "dense_HSC_degenerate",
            "threshold": (
                None if dense_selected is None else float(DENSE_HSC_GRID[dense_selected])
            ),
        }
    ] + [{"kind": "CAPF", **parameter} for parameter in capf_parameters]
    selected, adapt_utility, adapt_risk = select_on_adaptation(
        family_aucst, family_loss, adapt_idx, risk_margin=risk_margin
    )
    certificate = certify_frozen_choice(family_loss, selected, cert_idx)
    deployed_index = selected if certificate["certified"] else None
    if deployed_index is None:
        deployed_expert = "ROOT_fallback"
        test_values = _root_values(len(test_idx))
        test_risk: float | list[float] = (
            0.0 if not prefix else np.zeros(posteriors.shape[1]).tolist()
        )
    else:
        deployed_expert = (
            "dense_HSC_degenerate" if deployed_index == 0 else "PAC_CAPF"
        )
        test_values = family_aucst[deployed_index, test_idx].astype(np.float64)
        test_risk = np.asarray(
            family_loss[deployed_index, test_idx].mean(axis=0)
        ).tolist()
    feasible = (
        adapt_risk <= risk_margin
        if adapt_risk.ndim == 1
        else np.all(adapt_risk <= risk_margin, axis=1)
    )
    result = {
        "power_aware_risk_margin": risk_margin,
        "base_policy": {
            "selected": None if policy_selected is None else float(POLICY_GRID[policy_selected]),
            "adaptation_utility": (
                None if policy_selected is None else float(policy_adapt_utility[policy_selected])
            ),
            "adaptation_risk": (
                None if policy_selected is None else np.asarray(policy_adapt_risk[policy_selected]).tolist()
            ),
        },
        "base_dense_hsc": {
            "selected": (
                None if dense_selected is None else float(DENSE_HSC_GRID[dense_selected])
            ),
            "adaptation_utility": (
                None if dense_selected is None else float(dense_adapt_utility[dense_selected])
            ),
            "adaptation_risk": (
                None if dense_selected is None else np.asarray(dense_adapt_risk[dense_selected]).tolist()
            ),
        },
        "final_family_size": len(family_parameters),
        "adaptation_feasible_candidates": int(feasible.sum()),
        "selected": None if selected is None else family_parameters[selected],
        "adaptation_utility": (
            None if selected is None else float(adapt_utility[selected])
        ),
        "adaptation_risk": (
            None if selected is None else np.asarray(adapt_risk[selected]).tolist()
        ),
        "certificate": certificate,
        "familywise_multiplicity": 12 if prefix else 1,
        "deployed_expert": deployed_expert,
        "test_aucst": float(test_values.mean()),
        "test_risk": test_risk,
    }
    return result, test_values


def _evaluate_seed(
    backbone_seed: int,
    cache_path: Path,
    hierarchy: Any,
    source_tree_metadata: dict[str, Any],
    alignment: dict[str, str] | None,
    variant: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        posteriors = cache["leaf_posteriors"].astype(np.float32, copy=False)
        policy_nodes = cache["policy_nodes"].astype(np.uint16, copy=False)
        policy_grid = cache["policy_grid"].astype(np.float64)
        labels = cache["labels"].astype(np.int64)
        regions = cache["regions"].astype(str)
        parcel_ids = cache["parcel_ids"].astype(str)
    if metadata.get("model_seed") != 0:
        raise ValueError(f"cache does not use frozen policy seed 0: {cache_path}")
    if metadata.get("tree") != tree_fingerprint(hierarchy):
        raise ValueError(f"cache hierarchy differs from frozen source tree: {cache_path}")
    expected_members = source_tree_metadata.get("tree_member_checkpoint_sha256")
    cached_members = metadata.get("tree_member_checkpoint_sha256")
    if cached_members is None:
        if not expected_members[0].startswith(metadata.get("baseline_checkpoint_hash", "")):
            raise ValueError(f"legacy cache source-tree checkpoint differs: {cache_path}")
    elif cached_members != expected_members:
        raise ValueError(f"cache source-tree checkpoint differs: {cache_path}")
    if not np.array_equal(policy_grid, POLICY_GRID):
        raise ValueError(f"cache policy grid differs: {cache_path}")
    n = len(labels)
    if posteriors.shape[:2] != (n, 12) or policy_nodes.shape != (21, n, 12):
        raise ValueError(f"unexpected trajectory-cache shapes: {cache_path}")

    cluster_ids = np.char.add(np.char.add(regions, "::"), parcel_ids)
    if len(np.unique(cluster_ids)) != n:
        raise ValueError(f"duplicate region/parcel deployment units: {cache_path}")
    current_alignment = {
        "labels_sha256": _array_sha256(labels),
        "regions_sha256": _array_sha256(np.char.encode(regions, "utf-8")),
        "parcel_ids_sha256": _array_sha256(np.char.encode(parcel_ids, "utf-8")),
    }
    if alignment is not None and current_alignment != alignment:
        raise ValueError(f"backbone caches are not target-row aligned: {cache_path}")

    adapt_idx, cert_idx, test_idx = three_way_partition(n, N_ADAPT, N_CERT, SPLIT_SEED)
    policy_aucst, policy_wrong = _candidate_metrics(hierarchy, policy_nodes, labels)
    dense_independent = hsc_independent_grid(hierarchy, posteriors, DENSE_HSC_GRID)
    dense_nodes, dense_aucst, dense_wrong = _project_and_metrics(
        hierarchy, dense_independent, labels
    )

    methods: dict[str, Any] = {"policy": {}, "dense_hsc": {}, "capf_safe": {}}
    comparisons: dict[str, Any] = {}
    offline_margin = (
        power_aware_risk_margin(False) if variant == "pac" else ADAPT_RISK_MARGIN
    )
    baseline_method = _method_result_with_margin if variant == "pac" else _method_result
    policy_offline, _ = baseline_method(
        parameters=POLICY_GRID.tolist(), utility=policy_aucst, loss=policy_wrong,
        adapt_idx=adapt_idx, cert_idx=cert_idx, test_idx=test_idx,
        **({"risk_margin": offline_margin} if variant == "pac" else {})
    )
    dense_offline, dense_offline_values = baseline_method(
        parameters=DENSE_HSC_GRID.tolist(), utility=dense_aucst, loss=dense_wrong,
        adapt_idx=adapt_idx, cert_idx=cert_idx, test_idx=test_idx,
        **({"risk_margin": offline_margin} if variant == "pac" else {})
    )
    capf_method = (
        _pac_capf_method_with_labels if variant == "pac" else _capf_method_with_labels
    )
    capf_offline, capf_offline_values = capf_method(
        hierarchy=hierarchy, labels=labels, posteriors=posteriors,
        policy_nodes=policy_nodes, policy_aucst=policy_aucst, policy_loss=policy_wrong,
        dense_nodes=dense_nodes, dense_aucst=dense_aucst, dense_loss=dense_wrong,
        adapt_idx=adapt_idx, cert_idx=cert_idx, test_idx=test_idx, prefix=False
    )
    methods["policy"]["offline"] = policy_offline
    methods["dense_hsc"]["offline"] = dense_offline
    methods["capf_safe"]["offline"] = capf_offline
    mean, low, high = _paired_bootstrap_mean_ci(capf_offline_values - dense_offline_values)
    comparisons["offline_capf_minus_dense_hsc"] = {"mean": mean, "ci95": [low, high]}

    policy_prefix_loss = prefix_loss_matrix(hierarchy, policy_nodes, labels)
    dense_prefix_loss = prefix_loss_matrix(hierarchy, dense_nodes, labels)
    prefix_margin = (
        power_aware_risk_margin(True) if variant == "pac" else ADAPT_RISK_MARGIN
    )
    policy_prefix, _ = baseline_method(
        parameters=POLICY_GRID.tolist(), utility=policy_aucst, loss=policy_prefix_loss,
        adapt_idx=adapt_idx, cert_idx=cert_idx, test_idx=test_idx,
        **({"risk_margin": prefix_margin} if variant == "pac" else {})
    )
    dense_prefix, dense_prefix_values = baseline_method(
        parameters=DENSE_HSC_GRID.tolist(), utility=dense_aucst, loss=dense_prefix_loss,
        adapt_idx=adapt_idx, cert_idx=cert_idx, test_idx=test_idx,
        **({"risk_margin": prefix_margin} if variant == "pac" else {})
    )
    capf_prefix, capf_prefix_values = capf_method(
        hierarchy=hierarchy, labels=labels, posteriors=posteriors,
        policy_nodes=policy_nodes, policy_aucst=policy_aucst, policy_loss=policy_prefix_loss,
        dense_nodes=dense_nodes, dense_aucst=dense_aucst, dense_loss=dense_prefix_loss,
        adapt_idx=adapt_idx, cert_idx=cert_idx, test_idx=test_idx, prefix=True
    )
    methods["policy"]["prefix"] = policy_prefix
    methods["dense_hsc"]["prefix"] = dense_prefix
    methods["capf_safe"]["prefix"] = capf_prefix
    mean, low, high = _paired_bootstrap_mean_ci(capf_prefix_values - dense_prefix_values)
    comparisons["prefix_capf_minus_dense_hsc"] = {"mean": mean, "ci95": [low, high]}

    return {
        "backbone_seed": backbone_seed,
        "fixed_policy_seed": 0,
        "variant": variant,
        "n_target": n,
        "n_adapt": len(adapt_idx),
        "n_cert": len(cert_idx),
        "n_test": len(test_idx),
        "provenance": {
            "trajectory_cache": str(cache_path),
            "trajectory_cache_sha256": _file_sha256(cache_path),
            "backbone_checkpoint_hash": metadata["baseline_checkpoint_hash"],
            "policy_checkpoint_hash": metadata["checkpoint_hash"],
            "adapt_parcel_ids_hash": _parcel_ids_hash(cluster_ids[adapt_idx].tolist()),
            "cert_parcel_ids_hash": _parcel_ids_hash(cluster_ids[cert_idx].tolist()),
            "test_parcel_ids_hash": _parcel_ids_hash(cluster_ids[test_idx].tolist()),
        },
        "methods": methods,
        "comparisons": comparisons,
    }, current_alignment


def _summary(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    values = {
        estimand: [row["comparisons"][f"{estimand}_capf_minus_dense_hsc"] for row in rows]
        for estimand in ("offline", "prefix")
    }
    summary: dict[str, Any] = {"mode": mode}
    for estimand, items in values.items():
        summary[estimand] = {
            "positive_ci_seeds": sum(item["ci95"][0] > 0.0 for item in items),
            "negative_ci_seeds": sum(item["ci95"][1] < 0.0 for item in items),
            "noninferior_ci_seeds_margin_minus_0_005": sum(
                item["ci95"][0] > -0.005 for item in items
            ),
            "mean_delta_aucst": float(np.mean([item["mean"] for item in items])),
            "capf_deployed_seeds": sum(
                row["methods"]["capf_safe"][estimand]["deployed_expert"]
                in {"CAPF", "PAC_CAPF"}
                for row in rows
            ),
            "non_root_deployments": sum(
                row["methods"]["capf_safe"][estimand]["deployed_expert"] != "ROOT_fallback"
                for row in rows
            ),
        }
    if mode == "development":
        gate = all(
            summary[estimand]["negative_ci_seeds"] == 0
            and summary[estimand]["positive_ci_seeds"] >= 3
            and summary[estimand]["mean_delta_aucst"] >= 0.01
            and summary[estimand]["capf_deployed_seeds"] >= 3
            for estimand in ("offline", "prefix")
        )
    else:
        gate = all(
            summary[estimand]["noninferior_ci_seeds_margin_minus_0_005"] == 5
            and summary[estimand]["positive_ci_seeds"] >= 3
            and summary[estimand]["mean_delta_aucst"] >= 0.01
            and summary[estimand]["capf_deployed_seeds"] >= 3
            and summary[estimand]["non_root_deployments"] >= 4
            for estimand in ("offline", "prefix")
        )
    summary["gate_passed"] = gate
    return summary


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"backbone_seed": row["backbone_seed"]}
    for estimand in ("offline", "prefix"):
        method = row["methods"]["capf_safe"][estimand]
        comparison = row["comparisons"][f"{estimand}_capf_minus_dense_hsc"]
        selected = method["capf"]["selected"] if "capf" in method else method["selected"]
        result[f"{estimand}_capf_parameter"] = json.dumps(selected)
        result[f"{estimand}_deployed_expert"] = method["deployed_expert"]
        result[f"{estimand}_capf_aucst"] = method["test_aucst"]
        result[f"{estimand}_dense_aucst"] = row["methods"]["dense_hsc"][estimand]["test_aucst"]
        result[f"{estimand}_delta"] = comparison["mean"]
        result[f"{estimand}_ci_low"] = comparison["ci95"][0]
        result[f"{estimand}_ci_high"] = comparison["ci95"][1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree-logits-dir", type=Path, required=True)
    parser.add_argument("--cache", action="append", required=True, help="SEED=PATH")
    parser.add_argument("--mode", choices=("development", "prospective"), required=True)
    parser.add_argument("--variant", choices=("v1", "pac"), required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    cache_specs: list[tuple[int, Path]] = []
    for specification in args.cache:
        seed_text, separator, path_text = specification.partition("=")
        if not separator:
            raise ValueError(f"cache must be SEED=PATH: {specification}")
        cache_specs.append((int(seed_text), Path(path_text)))
    expected = DEVELOPMENT_SEEDS if args.mode == "development" else PROSPECTIVE_SEEDS
    if sorted(seed for seed, _ in cache_specs) != expected:
        raise ValueError(f"expected exactly backbone seeds {expected}")

    source_tree_metadata, hierarchy = _load_source_tree(args.tree_logits_dir)
    rows: list[dict[str, Any]] = []
    alignment: dict[str, str] | None = None
    for position, (seed, path) in enumerate(sorted(cache_specs), start=1):
        row, current_alignment = _evaluate_seed(
            seed, path, hierarchy, source_tree_metadata, alignment, args.variant
        )
        alignment = current_alignment
        rows.append(row)
        off = row["comparisons"]["offline_capf_minus_dense_hsc"]["mean"]
        pre = row["comparisons"]["prefix_capf_minus_dense_hsc"]["mean"]
        print(f"[{position}/{len(expected)}] seed={seed} offline={off:.6f} prefix={pre:.6f}", flush=True)

    for key in ("adapt_parcel_ids_hash", "cert_parcel_ids_hash", "test_parcel_ids_hash"):
        if len({row["provenance"][key] for row in rows}) != 1:
            raise ValueError(f"{key} differs across backbone seeds")
    payload = {
        "status": "COMPLETE",
        "method": (
            "Power-Aware Certified Agreement-Persistent Fusion"
            if args.variant == "pac"
            else "Certified Agreement-Persistent Fusion"
        ),
        "acronym": "PAC-CAPF" if args.variant == "pac" else "CAPF-v1",
        "variant": args.variant,
        "mode": args.mode,
        "protocol": {
            "tau_grid": CAPF_TAU_GRID.tolist(),
            "persistence_grid": list(CAPF_PERSISTENCE_GRID),
            "n_adapt": N_ADAPT,
            "n_cert": N_CERT,
            "split_seed": SPLIT_SEED,
            "adaptation_risk_margin": ADAPT_RISK_MARGIN,
            "power_aware_risk_margin": (
                {
                    "offline": power_aware_risk_margin(False),
                    "prefix": power_aware_risk_margin(True),
                }
                if args.variant == "pac"
                else None
            ),
            "rho": RHO,
            "delta": DELTA,
            "capf_safe_multiplicity": {"offline": 2, "prefix": 24},
            "dense_baseline_multiplicity": {"offline": 1, "prefix": 12},
        },
        "summary": _summary(rows, args.mode),
        "rows": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_rows = [_csv_row(row) for row in rows]
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
