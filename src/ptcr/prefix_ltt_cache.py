"""Prefix-uniform LTT from reusable trajectory caches.

This is the statistically valid conservative version of cutoff-wise testing:
one operating point is chosen only if it is certified at every cumulative
prefix.  Switching operating points after inspecting the same calibration
sample would create an untested composite trajectory, so adaptive switching is
deliberately not claimed here.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_occupancy_ltt import (
    DELTA,
    RHO,
    _file_sha256,
    _fixed_random_partition,
    _paired_bootstrap_mean_ci,
    _per_parcel_aucst_wrong,
    _safe_output_path,
    _select_certified_max_utility,
)
from ptcr.hsc import HcatHierarchy
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    SOURCE_RESULT_NAME,
    TRAJECTORY_CACHE_NAME,
    _project_and_metrics,
    hsc_independent_grid,
)

OUTPUT_NAME = "ap_ltt_prefix_uniform_split0.json"


def prefix_loss_matrix(
    hierarchy: HcatHierarchy, nodes: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Return candidate×parcel×cutoff cumulative wrong-branch loss."""
    trajectories = np.asarray(nodes, dtype=np.int64)
    targets = np.asarray(labels, dtype=np.int64)
    if trajectories.ndim != 3 or trajectories.shape[1] != len(targets):
        raise ValueError("nodes must be [candidate, parcel, cutoff]")
    correct = np.asarray(hierarchy.descendants)[
        trajectories, targets[None, :, None]
    ]
    wrong = (~correct).astype(np.float32)
    denominator = np.arange(1, wrong.shape[2] + 1, dtype=np.float32)
    return np.cumsum(wrong, axis=2) / denominator[None, None, :]


def certify_all_prefixes(
    prefix_loss: np.ndarray,
    cal_idx: np.ndarray,
    *,
    rho: float = RHO,
    delta: float = DELTA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bonferroni-certify every candidate×prefix null simultaneously."""
    losses = np.asarray(prefix_loss, dtype=np.float64)
    if losses.ndim != 3 or len(cal_idx) == 0:
        raise ValueError("prefix loss must be [candidate, parcel, cutoff] with calibration data")
    candidates, _, cutoffs = losses.shape
    risk = losses[:, cal_idx].mean(axis=1)
    gap = np.maximum(rho - risk, 0.0)
    p_values = np.where(risk < rho, np.exp(-2.0 * len(cal_idx) * gap**2), 1.0)
    cell_certified = p_values <= delta / (candidates * cutoffs)
    all_prefixes_certified = cell_certified.all(axis=1)
    return all_prefixes_certified, cell_certified, risk


def _method(
    hierarchy: HcatHierarchy,
    nodes: np.ndarray,
    aucst: np.ndarray,
    parameters: list[float],
    labels: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict[str, Any], int | None, np.ndarray]:
    prefix_loss = prefix_loss_matrix(hierarchy, nodes, labels)
    safe, cell_certified, cal_risk = certify_all_prefixes(prefix_loss, cal_idx)
    selected = _select_certified_max_utility(
        safe, aucst[:, cal_idx].mean(axis=1)
    )
    if selected is None:
        selected_parameter: float | str = "ROOT_fallback"
        test_aucst = np.zeros(len(test_idx), dtype=np.float64)
        test_prefix_risk = np.zeros(nodes.shape[2], dtype=np.float64)
        selected_cal_risk = None
    else:
        selected_parameter = parameters[selected]
        test_aucst = aucst[selected, test_idx].astype(np.float64)
        test_prefix_risk = prefix_loss[selected, test_idx].mean(axis=0)
        selected_cal_risk = cal_risk[selected].tolist()
    result = {
        "selected": selected_parameter,
        "all_prefix_certified_candidates": int(safe.sum()),
        "certified_candidate_cutoff_cells": int(cell_certified.sum()),
        "total_candidate_cutoff_cells": int(cell_certified.size),
        "selected_cal_prefix_risk": selected_cal_risk,
        "test_aucst": float(test_aucst.mean()),
        "test_prefix_risk": test_prefix_risk.tolist(),
        "test_all_prefix_risk_le_rho": bool(np.all(test_prefix_risk <= RHO)),
    }
    return result, selected, test_aucst


def analyze_cache(cache_path: Path, output_name: str = OUTPUT_NAME) -> Path:
    source_path = cache_path.parent / SOURCE_RESULT_NAME
    source = json.loads(source_path.read_text(encoding="utf-8"))
    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        labels = cache["labels"].astype(np.int64)
        source_supported = cache["source_supported"].astype(bool)
        posteriors = cache["leaf_posteriors"].astype(np.float32, copy=False)
        policy_nodes = cache["policy_nodes"].astype(np.uint16, copy=False)
        policy_grid = cache["policy_grid"].astype(np.float64)
    if metadata["checkpoint_hash"] != source["provenance"]["checkpoint_hash"]:
        raise ValueError(f"checkpoint mismatch: {cache_path}")
    hierarchy = HcatHierarchy.from_classes(tuple(metadata["classes"]))
    population_idx = np.flatnonzero(source_supported)
    cal_idx, test_idx = _fixed_random_partition(
        population_idx,
        int(source["n_cal"]),
        int(source["provenance"]["split_seed"]),
    )

    policy_aucst = np.empty((len(policy_nodes), len(labels)), dtype=np.float32)
    for candidate, trajectory in enumerate(policy_nodes):
        policy_aucst[candidate] = _per_parcel_aucst_wrong(
            hierarchy, trajectory, labels
        )[0]
    dense_independent = hsc_independent_grid(
        hierarchy, posteriors, DENSE_HSC_GRID
    )
    dense_nodes, dense_aucst, _dense_wrong = _project_and_metrics(
        hierarchy, dense_independent, labels
    )
    policy, _policy_selected, policy_test_aucst = _method(
        hierarchy, policy_nodes, policy_aucst, policy_grid.tolist(),
        labels, cal_idx, test_idx
    )
    dense, _dense_selected, dense_test_aucst = _method(
        hierarchy, dense_nodes, dense_aucst, DENSE_HSC_GRID.tolist(),
        labels, cal_idx, test_idx
    )
    # ROOT fallback is a real deployed method with zero utility, not missing
    # data.  Keep it in paired differences and macro summaries.
    mean, low, high = _paired_bootstrap_mean_ci(
        policy_test_aucst - dense_test_aucst
    )
    comparison = {"mean": mean, "ci95": [low, high]}

    result = {
        "step": "prefix_uniform_ltt",
        "region": source["region"],
        "model_seed": int(metadata["model_seed"]),
        "n_cal": len(cal_idx),
        "n_test": len(test_idx),
        "protocol": {
            "population": "source_supported",
            "split_seed": int(source["provenance"]["split_seed"]),
            "risk": "cumulative_mean_wrong_branch_at_every_prefix",
            "rho": RHO,
            "delta": DELTA,
            "multiplicity": "Bonferroni over candidate_times_cutoff separately per method",
            "selection": "one_static_operating_point_certified_at_all_prefixes",
            "causal_scope": "feature-prefix-valid; offline target-label calibration; not same-season adaptive switching",
            "why_no_switching": "calibration-selected switching creates an untested composite trajectory",
        },
        "provenance": {
            "trajectory_cache_hash": _file_sha256(cache_path, 16),
            "source_result_hash": _file_sha256(source_path, 16),
            "checkpoint_hash": metadata["checkpoint_hash"],
        },
        "methods": {"policy": policy, "dense_hsc": dense},
        "policy_minus_dense_hsc": comparison,
    }
    output_path = _safe_output_path(cache_path.parent, output_name)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path


def summarize(paths: list[Path], output_json: Path, output_csv: Path) -> None:
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    keys = {(x["region"], x["model_seed"]) for x in results}
    if len(results) != 27 or len(keys) != 27:
        raise ValueError("prefix result matrix is not 9 regions × 3 unique seeds")
    rows: list[dict[str, Any]] = []
    for result in sorted(results, key=lambda x: (x["region"], x["model_seed"])):
        comparison = result["policy_minus_dense_hsc"]
        rows.append(
            {
                "region": result["region"],
                "model_seed": result["model_seed"],
                "policy_selected": result["methods"]["policy"]["selected"],
                "policy_safe_candidates": result["methods"]["policy"]["all_prefix_certified_candidates"],
                "policy_aucst": result["methods"]["policy"]["test_aucst"],
                "policy_test_all_prefix_safe": result["methods"]["policy"]["test_all_prefix_risk_le_rho"],
                "dense_selected": result["methods"]["dense_hsc"]["selected"],
                "dense_safe_candidates": result["methods"]["dense_hsc"]["all_prefix_certified_candidates"],
                "dense_aucst": result["methods"]["dense_hsc"]["test_aucst"],
                "dense_test_all_prefix_safe": result["methods"]["dense_hsc"]["test_all_prefix_risk_le_rho"],
                "delta_aucst": comparison["mean"],
                "delta_ci_low": comparison["ci95"][0] if comparison["ci95"] else None,
                "delta_ci_high": comparison["ci95"][1] if comparison["ci95"] else None,
            }
        )
    payload = {
        "audit_status": "PASS",
        "n_results": 27,
        "policy_nonfallback": sum(x["policy_selected"] != "ROOT_fallback" for x in rows),
        "dense_nonfallback": sum(x["dense_selected"] != "ROOT_fallback" for x in rows),
        "policy_test_prefix_safe": sum(x["policy_test_all_prefix_safe"] for x in rows),
        "dense_test_prefix_safe": sum(x["dense_test_all_prefix_safe"] for x in rows),
        "rows": rows,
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
    print("PREFIX_LTT_DONE", flush=True)


if __name__ == "__main__":
    main()
