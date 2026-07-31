"""Evaluate dense HSC and a confidence-stopping+HSC baseline from one cache."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.confusion_tree import FlatLabelTree
from ptcr.eval_occupancy_ltt import (
    _file_sha256,
    _fixed_random_partition,
    _ltt_certify,
    _paired_bootstrap_mean_ci,
    _per_parcel_aucst_wrong,
    _safe_output_path,
    _select_certified_max_utility,
)
from ptcr.hsc import HcatHierarchy
from ptcr.tseg import monotone_project_tree

TRAJECTORY_CACHE_NAME = "ap_ltt_trajectory_cache_split0.npz"
SOURCE_RESULT_NAME = "ap_ltt_fixed_split0.json"
OUTPUT_NAME = "ap_ltt_strong_baselines_split0.json"
COARSE_HSC_GRID = np.arange(0.05, 1.0, 0.05)
DENSE_HSC_GRID = np.arange(0.01, 1.0, 0.01)
STOP_GRID = np.arange(0.05, 1.0, 0.05)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def _class_paths(hierarchy: FlatLabelTree | HcatHierarchy) -> np.ndarray:
    """Leaf-to-root paths, ROOT-padded to a common width."""
    paths: list[list[int]] = []
    for leaf in hierarchy.leaf_indices:
        path = [int(leaf)]
        node = int(leaf)
        while hierarchy.parent[node] >= 0:
            node = int(hierarchy.parent[node])
            path.append(node)
        paths.append(path)
    width = max(map(len, paths))
    table = np.zeros((len(paths), width), dtype=np.uint16)
    for row, path in enumerate(paths):
        table[row, : len(path)] = path
    return table


def hsc_independent_grid(
    hierarchy: FlatLabelTree | HcatHierarchy,
    posteriors: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Vectorized Climbing nodes for every threshold, parcel, and cutoff."""
    post = np.asarray(posteriors, dtype=np.float32)
    grid = np.asarray(thresholds, dtype=np.float64)
    n_classes = (
        hierarchy.n_classes
        if isinstance(hierarchy, FlatLabelTree)
        else len(hierarchy.classes)
    )
    if post.ndim != 3 or post.shape[2] != n_classes:
        raise ValueError("posteriors must have shape [parcel, cutoff, class]")
    if grid.ndim != 1 or len(grid) == 0 or np.any((grid <= 0) | (grid > 1)):
        raise ValueError("thresholds must be a nonempty vector in (0,1]")
    n, cutoffs, _ = post.shape
    paths = _class_paths(hierarchy)
    descendants = np.asarray(hierarchy.descendants.T, dtype=np.float32)
    out = np.empty((len(grid), n, cutoffs), dtype=np.uint16)
    rows = np.arange(n)[None, :]
    for cutoff in range(cutoffs):
        posterior = post[:, cutoff]
        probabilities = posterior @ descendants
        probabilities[:, 0] = 1.0
        selected_paths = paths[posterior.argmax(axis=1)]
        path_probabilities = probabilities[
            np.arange(n)[:, None], selected_paths
        ]
        first_eligible = (
            path_probabilities[None, :, :] >= grid[:, None, None]
        ).argmax(axis=2)
        out[:, :, cutoff] = selected_paths[rows, first_eligible]
    return out


def _project_and_metrics(
    hierarchy: HcatHierarchy, independent: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidates = len(independent)
    n = len(labels)
    nodes = np.empty_like(independent, dtype=np.uint16)
    aucst = np.empty((candidates, n), dtype=np.float32)
    wrong = np.empty((candidates, n), dtype=np.float32)
    for candidate in range(candidates):
        trajectory = monotone_project_tree(hierarchy, independent[candidate])
        nodes[candidate] = trajectory.astype(np.uint16, copy=False)
        candidate_aucst, candidate_wrong = _per_parcel_aucst_wrong(
            hierarchy, trajectory, labels
        )
        aucst[candidate] = candidate_aucst
        wrong[candidate] = candidate_wrong
    return nodes, aucst, wrong


def confidence_stop_hsc_grid(
    hierarchy: HcatHierarchy,
    posteriors: np.ndarray,
    hsc_independent: np.ndarray,
    labels: np.ndarray,
    stop_grid: np.ndarray = STOP_GRID,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """ROOT until confidence stopping, then hold the HSC node at halt time.

    The final cutoff is a forced halt.  This is a directly adapted
    Ringel-style confidence stopper evaluated under our common wrong-branch
    risk, not a reimplementation of Ringel et al.'s accuracy-gap estimand.
    """
    post = np.asarray(posteriors)
    stop_values = np.asarray(stop_grid, dtype=np.float64)
    n, cutoffs, _ = post.shape
    hsc_candidates = len(hsc_independent)
    total = len(stop_values) * hsc_candidates
    aucst = np.empty((total, n), dtype=np.float32)
    wrong = np.empty((total, n), dtype=np.float32)
    parameters: list[dict[str, float]] = []
    confidence = post.max(axis=2)
    rows = np.arange(n)
    candidate = 0
    for stop_threshold in stop_values:
        crossed = confidence >= stop_threshold
        crossed[:, -1] = True
        halt = crossed.argmax(axis=1)
        for hsc_index, hsc_threshold in enumerate(COARSE_HSC_GRID):
            selected = hsc_independent[hsc_index, rows, halt]
            trajectory = np.zeros((n, cutoffs), dtype=np.uint16)
            for cutoff in range(cutoffs):
                publish = cutoff >= halt
                trajectory[publish, cutoff] = selected[publish]
            candidate_aucst, candidate_wrong = _per_parcel_aucst_wrong(
                hierarchy, trajectory, labels
            )
            aucst[candidate] = candidate_aucst
            wrong[candidate] = candidate_wrong
            parameters.append(
                {
                    "stop_threshold": float(stop_threshold),
                    "hsc_threshold": float(hsc_threshold),
                }
            )
            candidate += 1
    return aucst, wrong, parameters


def _trajectory_failure_metrics(
    hierarchy: HcatHierarchy, trajectory: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    nodes = np.asarray(trajectory, dtype=np.int64)
    correct = np.asarray(hierarchy.descendants)[nodes, labels[:, None]]
    wrong = ~correct
    has_wrong = wrong.any(axis=1)
    first_wrong = np.where(has_wrong, wrong.argmax(axis=1) + 1, 0)
    information = np.asarray(hierarchy.information_coverage)[nodes] * correct
    return {
        "any_wrong_rate": float(has_wrong.mean()),
        "wrong_duration_cutoffs_mean": float(wrong.sum(axis=1).mean()),
        "first_wrong_cutoff_counts": {
            str(cutoff): int((first_wrong == cutoff).sum())
            for cutoff in range(nodes.shape[1] + 1)
        },
        "per_cutoff_wrong_rate": wrong.mean(axis=0).tolist(),
        "per_cutoff_correct_information": information.mean(axis=0).tolist(),
        "root_rate": (nodes == 0).mean(axis=0).tolist(),
    }


def _selected_result(
    hierarchy: HcatHierarchy,
    nodes: np.ndarray,
    aucst: np.ndarray,
    wrong: np.ndarray,
    parameters: list[Any],
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    labels: np.ndarray,
) -> tuple[dict[str, Any], int | None]:
    certified, cal_risk = _ltt_certify(wrong[:, cal_idx])
    selected = _select_certified_max_utility(
        certified, aucst[:, cal_idx].mean(axis=1)
    )
    if selected is None:
        trajectory = np.zeros((len(test_idx), nodes.shape[2]), dtype=np.uint16)
        test_aucst = np.zeros(len(test_idx), dtype=np.float64)
        test_wrong = np.zeros(len(test_idx), dtype=np.float64)
        parameter: Any = "ROOT_fallback"
        selected_cal_risk = None
    else:
        trajectory = nodes[selected, test_idx]
        test_aucst = aucst[selected, test_idx].astype(np.float64)
        test_wrong = wrong[selected, test_idx].astype(np.float64)
        parameter = parameters[selected]
        selected_cal_risk = float(cal_risk[selected])
    result = {
        "selected": parameter,
        "cal_R": selected_cal_risk,
        "cal_certified_count": int(certified.sum()),
        "test_aucst": float(test_aucst.mean()),
        "test_wrong": float(test_wrong.mean()),
        "failure": _trajectory_failure_metrics(
            hierarchy, trajectory, labels[test_idx]
        ),
    }
    return result, selected


def analyze_cache(cache_path: Path, output_name: str = OUTPUT_NAME) -> Path:
    source_path = cache_path.parent / SOURCE_RESULT_NAME
    source = _load_json(source_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata["checkpoint_hash"] != source["provenance"]["checkpoint_hash"]:
            raise ValueError(f"checkpoint mismatch: {cache_path}")
        if metadata["split_file_hash"] != source["provenance"]["split_file_hash"]:
            raise ValueError(f"split mismatch: {cache_path}")
        labels = cache["labels"].astype(np.int64)
        source_supported = cache["source_supported"].astype(bool)
        posteriors = cache["leaf_posteriors"].astype(np.float32, copy=False)
        policy_nodes = cache["policy_nodes"].astype(np.uint16, copy=False)
        policy_grid = cache["policy_grid"].astype(np.float64)
        classes = tuple(metadata["classes"])

    hierarchy = HcatHierarchy.from_classes(classes)
    population_idx = np.flatnonzero(source_supported)
    cal_idx, test_idx = _fixed_random_partition(
        population_idx,
        n_cal=int(source["n_cal"]),
        split_seed=int(source["provenance"]["split_seed"]),
    )

    policy_aucst = np.empty((len(policy_nodes), len(labels)), dtype=np.float32)
    policy_wrong = np.empty_like(policy_aucst)
    for candidate, trajectory in enumerate(policy_nodes):
        a, w = _per_parcel_aucst_wrong(hierarchy, trajectory, labels)
        policy_aucst[candidate] = a
        policy_wrong[candidate] = w

    dense_independent = hsc_independent_grid(
        hierarchy, posteriors, DENSE_HSC_GRID
    )
    dense_nodes, dense_aucst, dense_wrong = _project_and_metrics(
        hierarchy, dense_independent, labels
    )
    coarse_indices = np.asarray(
        [int(np.flatnonzero(np.isclose(DENSE_HSC_GRID, x))[0]) for x in COARSE_HSC_GRID]
    )
    coarse_independent = dense_independent[coarse_indices]
    coarse_nodes = dense_nodes[coarse_indices]
    coarse_aucst = dense_aucst[coarse_indices]
    coarse_wrong = dense_wrong[coarse_indices]
    stop_aucst, stop_wrong, stop_parameters = confidence_stop_hsc_grid(
        hierarchy, posteriors, coarse_independent, labels
    )
    # Stopping trajectories are only required for the selected candidate; build
    # their compact node grid from parameters without retaining 361*N*T nodes.
    stop_nodes = np.zeros((len(stop_parameters), len(labels), posteriors.shape[1]), dtype=np.uint16)
    confidence = posteriors.max(axis=2)
    rows = np.arange(len(labels))
    for candidate, parameter in enumerate(stop_parameters):
        crossed = confidence >= parameter["stop_threshold"]
        crossed[:, -1] = True
        halt = crossed.argmax(axis=1)
        hsc_index = int(np.flatnonzero(np.isclose(COARSE_HSC_GRID, parameter["hsc_threshold"]))[0])
        selected = coarse_independent[hsc_index, rows, halt]
        for cutoff in range(posteriors.shape[1]):
            publish = cutoff >= halt
            stop_nodes[candidate, publish, cutoff] = selected[publish]

    policy, policy_selected = _selected_result(
        hierarchy, policy_nodes, policy_aucst, policy_wrong,
        policy_grid.tolist(), cal_idx, test_idx, labels
    )
    coarse, _coarse_selected = _selected_result(
        hierarchy, coarse_nodes, coarse_aucst, coarse_wrong,
        COARSE_HSC_GRID.tolist(), cal_idx, test_idx, labels
    )
    dense, dense_selected = _selected_result(
        hierarchy, dense_nodes, dense_aucst, dense_wrong,
        DENSE_HSC_GRID.tolist(), cal_idx, test_idx, labels
    )
    stopping, stopping_selected = _selected_result(
        hierarchy, stop_nodes, stop_aucst, stop_wrong,
        stop_parameters, cal_idx, test_idx, labels
    )

    # Exact regression audit against the already frozen fixed-split table.
    if policy["selected"] != source["policy"]["sel_bias"]:
        raise ValueError(f"policy selection changed: {cache_path}")
    if not np.isclose(policy["test_aucst"], source["policy"]["test_aucst"], atol=1e-7):
        raise ValueError(f"policy AUCST changed: {cache_path}")
    if coarse["selected"] != source["hsc"]["sel_theta"]:
        raise ValueError(f"coarse HSC selection changed: {cache_path}")
    if not np.isclose(coarse["test_aucst"], source["hsc"]["test_aucst"], atol=1e-7):
        raise ValueError(f"coarse HSC AUCST changed: {cache_path}")

    comparisons: dict[str, Any] = {}
    for name, selected, values in (
        ("policy_minus_dense_hsc", dense_selected, dense_aucst),
        ("policy_minus_stopping_hsc", stopping_selected, stop_aucst),
    ):
        if policy_selected is None or selected is None:
            comparisons[name] = {"mean": None, "ci95": None}
        else:
            delta = policy_aucst[policy_selected, test_idx] - values[selected, test_idx]
            mean, low, high = _paired_bootstrap_mean_ci(delta)
            comparisons[name] = {"mean": mean, "ci95": [low, high]}

    result = {
        "step": "strong_baselines_and_failure_analysis",
        "region": source["region"],
        "model_seed": int(metadata["model_seed"]),
        "n_cal": len(cal_idx),
        "n_test": len(test_idx),
        "protocol": {
            "population": "source_supported",
            "split_seed": int(source["provenance"]["split_seed"]),
            "rho": source["rho"],
            "delta": source["delta"],
            "risk_loss": "mean_cutoff_wrong_branch",
            "risk_bound": "iid_hoeffding_bonferroni_separately_per_method",
            "dense_hsc_grid": DENSE_HSC_GRID.tolist(),
            "stopping_grid": STOP_GRID.tolist(),
            "stopping_hsc_grid": COARSE_HSC_GRID.tolist(),
            "stopping_definition": "ROOT_before_first_leaf_confidence_crossing; forced_final_halt; hold_HSC_node_after_halt",
            "ringel_scope_note": "Ringel-style stopping composition, not their accuracy-gap estimand or conditional algorithm",
        },
        "provenance": {
            "trajectory_cache_hash": _file_sha256(cache_path, 16),
            "source_result_hash": _file_sha256(source_path, 16),
            "checkpoint_hash": metadata["checkpoint_hash"],
            "split_file_hash": metadata["split_file_hash"],
        },
        "methods": {
            "policy": policy,
            "coarse_hsc_regression": coarse,
            "dense_hsc": dense,
            "confidence_stopping_hsc": stopping,
        },
        "comparisons": comparisons,
    }
    output_path = _safe_output_path(cache_path.parent, output_name)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path


def _row(result: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "region": result["region"],
        "model_seed": result["model_seed"],
        "n_cal": result["n_cal"],
        "n_test": result["n_test"],
    }
    for name, method in result["methods"].items():
        row[f"{name}_selected"] = json.dumps(method["selected"], sort_keys=True)
        row[f"{name}_certified"] = method["cal_certified_count"]
        row[f"{name}_aucst"] = method["test_aucst"]
        row[f"{name}_wrong"] = method["test_wrong"]
        row[f"{name}_any_wrong"] = method["failure"]["any_wrong_rate"]
    for name, comparison in result["comparisons"].items():
        row[f"{name}_mean"] = comparison["mean"]
        row[f"{name}_ci_low"] = comparison["ci95"][0] if comparison["ci95"] else None
        row[f"{name}_ci_high"] = comparison["ci95"][1] if comparison["ci95"] else None
    return row


def summarize(paths: list[Path], output_json: Path, output_csv: Path) -> None:
    results = [_load_json(path) for path in paths]
    keys = {(x["region"], x["model_seed"]) for x in results}
    if len(results) != 27 or len(keys) != 27:
        raise ValueError(f"expected unique 27-cell matrix, found {len(results)} / {len(keys)}")
    rows = [_row(result) for result in sorted(results, key=lambda x: (x["region"], x["model_seed"]))]
    payload = {
        "audit_status": "PASS",
        "n_results": len(results),
        "rows": rows,
        "counts": {
            "policy_beats_dense_ci": sum(
                row["policy_minus_dense_hsc_ci_low"] is not None
                and row["policy_minus_dense_hsc_ci_low"] > 0
                for row in rows
            ),
            "policy_beats_stopping_ci": sum(
                row["policy_minus_stopping_hsc_ci_low"] is not None
                and row["policy_minus_stopping_hsc_ci_low"] > 0
                for row in rows
            ),
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    caches = sorted(args.runs_root.glob(f"*occupancy*/{TRAJECTORY_CACHE_NAME}"))
    if len(caches) != 27:
        raise ValueError(f"expected 27 trajectory caches, found {len(caches)}")
    outputs: list[Path] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(analyze_cache, path): path for path in caches}
        for future in as_completed(futures):
            output = future.result()
            outputs.append(output)
            print(f"[{len(outputs)}/27] {output.parent.name}", flush=True)
    summarize(outputs, args.output_json, args.output_csv)
    print("STRONG_BASELINES_DONE", flush=True)


if __name__ == "__main__":
    main()
