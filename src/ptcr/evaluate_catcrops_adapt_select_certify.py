"""Select on target adaptation data, then certify one frozen operating point.

This development diagnostic separates two uses of a finite target-label budget:
an adaptation subset may inspect an arbitrary finite candidate family, while an
independent certification subset tests only the already frozen choice.  The
same split and decision rule are applied to the learned policy and dense HSC.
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
from ptcr.prefix_ltt_cache import prefix_loss_matrix
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    hsc_independent_grid,
)

POLICY_GRID = np.arange(0.0, 21.0, 1.0)
ADAPT_RISK_MARGIN = 0.08
N_ADAPT = 1500
N_CERT = 3500
SPLIT_SEED = 0


def select_on_adaptation(
    utility: np.ndarray,
    loss: np.ndarray,
    adapt_idx: np.ndarray,
    *,
    risk_margin: float = ADAPT_RISK_MARGIN,
) -> tuple[int | None, np.ndarray, np.ndarray]:
    """Choose maximum-utility candidate satisfying adaptation risk constraints.

    ``loss`` is either candidate-by-parcel for the offline estimand or
    candidate-by-parcel-by-prefix for the prefix-uniform estimand.
    """

    utility = np.asarray(utility, dtype=np.float64)
    loss = np.asarray(loss, dtype=np.float64)
    adapt_idx = np.asarray(adapt_idx, dtype=np.int64)
    if utility.ndim != 2 or loss.ndim not in {2, 3}:
        raise ValueError("utility/loss must be candidate-by-parcel[/prefix]")
    if utility.shape[:2] != loss.shape[:2] or len(adapt_idx) == 0:
        raise ValueError("utility and loss must align on nonempty adaptation data")
    if not 0.0 <= risk_margin <= 1.0:
        raise ValueError("risk_margin must lie in [0, 1]")

    adapt_utility = utility[:, adapt_idx].mean(axis=1)
    adapt_risk = loss[:, adapt_idx].mean(axis=1)
    feasible = (
        adapt_risk <= risk_margin
        if adapt_risk.ndim == 1
        else np.all(adapt_risk <= risk_margin, axis=1)
    )
    if not np.any(feasible):
        return None, adapt_utility, adapt_risk
    selected = int(np.argmax(np.where(feasible, adapt_utility, -np.inf)))
    return selected, adapt_utility, adapt_risk


def certify_frozen_choice(
    loss: np.ndarray,
    selected: int | None,
    cert_idx: np.ndarray,
    *,
    rho: float = RHO,
    delta: float = DELTA,
) -> dict[str, Any]:
    """Hoeffding-certify only one adaptation-frozen candidate.

    Offline loss pays multiplicity one.  Prefix loss pays only the number of
    time prefixes; candidate-family size does not enter because selection used
    disjoint observations.
    """

    losses = np.asarray(loss, dtype=np.float64)
    cert_idx = np.asarray(cert_idx, dtype=np.int64)
    if losses.ndim not in {2, 3} or len(cert_idx) == 0:
        raise ValueError("loss must be candidate-by-parcel[/prefix] with certification data")
    if not 0.0 < delta < 1.0 or not 0.0 < rho < 1.0:
        raise ValueError("rho and delta must lie in (0, 1)")
    multiplicity = 1 if losses.ndim == 2 else losses.shape[2]
    threshold = delta / multiplicity
    if selected is None:
        return {
            "status": "NO_ADAPTATION_FEASIBLE_CANDIDATE",
            "certified": False,
            "multiplicity": multiplicity,
            "threshold": threshold,
            "risk_hat": None,
            "p_values": None,
        }
    if not 0 <= selected < losses.shape[0]:
        raise ValueError("selected candidate is out of range")

    risk_hat = losses[selected, cert_idx].mean(axis=0)
    gap = np.maximum(rho - risk_hat, 0.0)
    p_values = np.where(
        risk_hat < rho,
        np.exp(-2.0 * len(cert_idx) * gap**2),
        1.0,
    )
    certified = bool(np.all(p_values <= threshold))
    return {
        "status": "CERTIFIED" if certified else "REJECTED_ROOT_FALLBACK",
        "certified": certified,
        "multiplicity": multiplicity,
        "threshold": threshold,
        "risk_hat": np.asarray(risk_hat).tolist(),
        "p_values": np.asarray(p_values).tolist(),
    }


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _method_result(
    *,
    parameters: list[float],
    utility: np.ndarray,
    loss: np.ndarray,
    adapt_idx: np.ndarray,
    cert_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    selected, adapt_utility, adapt_risk = select_on_adaptation(
        utility, loss, adapt_idx
    )
    certificate = certify_frozen_choice(loss, selected, cert_idx)
    deployed = selected if certificate["certified"] else None
    if deployed is None:
        test_utility = np.zeros(len(test_idx), dtype=np.float64)
        test_risk: float | list[float] = (
            0.0 if loss.ndim == 2 else np.zeros(loss.shape[2]).tolist()
        )
    else:
        test_utility = utility[deployed, test_idx].astype(np.float64)
        test_risk_values = loss[deployed, test_idx].mean(axis=0)
        test_risk = np.asarray(test_risk_values).tolist()
    result = {
        "adaptation_selected": (
            "ROOT_fallback_no_feasible_candidate"
            if selected is None
            else float(parameters[selected])
        ),
        "adaptation_selected_index": selected,
        "adaptation_feasible_candidates": int(
            np.sum(
                adapt_risk <= ADAPT_RISK_MARGIN
                if adapt_risk.ndim == 1
                else np.all(adapt_risk <= ADAPT_RISK_MARGIN, axis=1)
            )
        ),
        "adaptation_selected_utility": (
            None if selected is None else float(adapt_utility[selected])
        ),
        "adaptation_selected_risk": (
            None if selected is None else np.asarray(adapt_risk[selected]).tolist()
        ),
        "certificate": certificate,
        "deployed": (
            "ROOT_fallback" if deployed is None else float(parameters[deployed])
        ),
        "test_aucst": float(test_utility.mean()),
        "test_risk": test_risk,
    }
    return result, test_utility


def _evaluate_seed(
    backbone_seed: int,
    cache_path: Path,
    hierarchy: Any,
    source_tree_metadata: dict[str, Any],
    alignment: dict[str, str] | None,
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
    expected_tree_members = source_tree_metadata.get("tree_member_checkpoint_sha256")
    cached_tree_members = metadata.get("tree_member_checkpoint_sha256")
    if cached_tree_members is None:
        # The first seed-factorial cache predates the explicit tree-member
        # field.  In that legacy case the backbone itself supplied the tree;
        # require its recorded truncated hash to match the frozen full hash.
        expected_hash = expected_tree_members[0]
        recorded_hash = metadata.get("baseline_checkpoint_hash", "")
        if not expected_hash.startswith(recorded_hash):
            raise ValueError(f"legacy cache source-tree checkpoint differs: {cache_path}")
    elif cached_tree_members != expected_tree_members:
        raise ValueError(f"cache source-tree checkpoint differs: {cache_path}")
    if not np.array_equal(policy_grid, POLICY_GRID):
        raise ValueError(f"cache policy grid differs from frozen grid: {cache_path}")
    n = len(labels)
    if posteriors.shape[:2] != (n, 12) or policy_nodes.shape != (21, n, 12):
        raise ValueError(f"unexpected trajectory-cache shapes: {cache_path}")
    if len(regions) != n or len(parcel_ids) != n:
        raise ValueError(f"parcel provenance is not row-aligned: {cache_path}")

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

    adapt_idx, cert_idx, test_idx = three_way_partition(
        n, N_ADAPT, N_CERT, SPLIT_SEED
    )
    policy_aucst, policy_wrong = _candidate_metrics(
        hierarchy, policy_nodes, labels
    )
    dense_independent = hsc_independent_grid(
        hierarchy, posteriors, DENSE_HSC_GRID
    )
    dense_nodes, dense_aucst, dense_wrong = _project_and_metrics(
        hierarchy, dense_independent, labels
    )

    methods: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    offline_values: dict[str, np.ndarray] = {}
    for name, parameters, utility, loss in (
        ("policy", POLICY_GRID.tolist(), policy_aucst, policy_wrong),
        ("dense_hsc", DENSE_HSC_GRID.tolist(), dense_aucst, dense_wrong),
    ):
        methods.setdefault(name, {})["offline"], offline_values[name] = _method_result(
            parameters=parameters,
            utility=utility,
            loss=loss,
            adapt_idx=adapt_idx,
            cert_idx=cert_idx,
            test_idx=test_idx,
        )
    mean, low, high = _paired_bootstrap_mean_ci(
        offline_values["policy"] - offline_values["dense_hsc"]
    )
    comparisons["offline_policy_minus_dense_hsc"] = {
        "mean": mean,
        "ci95": [low, high],
    }

    policy_prefix_loss = prefix_loss_matrix(hierarchy, policy_nodes, labels)
    dense_prefix_loss = prefix_loss_matrix(hierarchy, dense_nodes, labels)
    prefix_values: dict[str, np.ndarray] = {}
    for name, parameters, utility, loss in (
        ("policy", POLICY_GRID.tolist(), policy_aucst, policy_prefix_loss),
        ("dense_hsc", DENSE_HSC_GRID.tolist(), dense_aucst, dense_prefix_loss),
    ):
        methods[name]["prefix"], prefix_values[name] = _method_result(
            parameters=parameters,
            utility=utility,
            loss=loss,
            adapt_idx=adapt_idx,
            cert_idx=cert_idx,
            test_idx=test_idx,
        )
    mean, low, high = _paired_bootstrap_mean_ci(
        prefix_values["policy"] - prefix_values["dense_hsc"]
    )
    comparisons["prefix_policy_minus_dense_hsc"] = {
        "mean": mean,
        "ci95": [low, high],
    }

    result = {
        "backbone_seed": backbone_seed,
        "fixed_policy_seed": 0,
        "n_target": n,
        "n_adapt": len(adapt_idx),
        "n_cert": len(cert_idx),
        "n_test": len(test_idx),
        "provenance": {
            "trajectory_cache": str(cache_path),
            "trajectory_cache_sha256": _file_sha256(cache_path),
            "backbone_checkpoint_hash": metadata["baseline_checkpoint_hash"],
            "policy_checkpoint_hash": metadata["checkpoint_hash"],
            "tree": metadata["tree"],
            "adapt_parcel_ids_hash": _parcel_ids_hash(cluster_ids[adapt_idx].tolist()),
            "cert_parcel_ids_hash": _parcel_ids_hash(cluster_ids[cert_idx].tolist()),
            "test_parcel_ids_hash": _parcel_ids_hash(cluster_ids[test_idx].tolist()),
        },
        "methods": methods,
        "comparisons": comparisons,
    }
    return result, current_alignment


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    offline = [
        row["comparisons"]["offline_policy_minus_dense_hsc"] for row in rows
    ]
    prefix = [
        row["comparisons"]["prefix_policy_minus_dense_hsc"] for row in rows
    ]
    offline_wins = sum(item["ci95"][0] > 0.0 for item in offline)
    prefix_wins = sum(item["ci95"][0] > 0.0 for item in prefix)
    both_wins = sum(
        off["ci95"][0] > 0.0 and pre["ci95"][0] > 0.0
        for off, pre in zip(offline, prefix, strict=True)
    )
    offline_mean = float(np.mean([item["mean"] for item in offline]))
    prefix_mean = float(np.mean([item["mean"] for item in prefix]))
    success = both_wins >= 6 and offline_mean >= 0.01 and prefix_mean >= 0.01
    return {
        "offline_positive_ci_seeds": offline_wins,
        "prefix_positive_ci_seeds": prefix_wins,
        "both_positive_ci_seeds": both_wins,
        "mean_offline_delta_aucst": offline_mean,
        "mean_prefix_delta_aucst": prefix_mean,
        "frozen_success_rule_passed": success,
        "dynamic_schedule_gate": "OPEN" if success else "CLOSED",
    }


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"backbone_seed": row["backbone_seed"]}
    for method in ("policy", "dense_hsc"):
        for estimand in ("offline", "prefix"):
            value = row["methods"][method][estimand]
            prefix = f"{method}_{estimand}"
            result[f"{prefix}_adapt_selected"] = value["adaptation_selected"]
            result[f"{prefix}_certified"] = value["certificate"]["certified"]
            result[f"{prefix}_deployed"] = value["deployed"]
            result[f"{prefix}_test_aucst"] = value["test_aucst"]
    for estimand in ("offline", "prefix"):
        value = row["comparisons"][f"{estimand}_policy_minus_dense_hsc"]
        result[f"{estimand}_delta"] = value["mean"]
        result[f"{estimand}_ci_low"] = value["ci95"][0]
        result[f"{estimand}_ci_high"] = value["ci95"][1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree-logits-dir", type=Path, required=True)
    parser.add_argument(
        "--cache",
        action="append",
        required=True,
        help="Repeat BACKBONE_SEED=TRAJECTORY_CACHE_PATH",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    cache_specs: list[tuple[int, Path]] = []
    for specification in args.cache:
        seed_text, separator, path_text = specification.partition("=")
        if not separator:
            raise ValueError(f"cache must be BACKBONE_SEED=PATH: {specification}")
        cache_specs.append((int(seed_text), Path(path_text)))
    expected_seeds = [0, 1, 2, 3, 4, 5, 7, 42]
    if sorted(seed for seed, _ in cache_specs) != expected_seeds:
        raise ValueError(f"expected exactly backbone seeds {expected_seeds}")

    source_tree_metadata, hierarchy = _load_source_tree(args.tree_logits_dir)
    rows: list[dict[str, Any]] = []
    alignment: dict[str, str] | None = None
    for position, (seed, cache_path) in enumerate(sorted(cache_specs), start=1):
        row, current_alignment = _evaluate_seed(
            seed, cache_path, hierarchy, source_tree_metadata, alignment
        )
        alignment = current_alignment
        rows.append(row)
        comparison = row["comparisons"]
        print(
            f"[{position}/8] backbone={seed} "
            f"offline_delta={comparison['offline_policy_minus_dense_hsc']['mean']:.6f} "
            f"prefix_delta={comparison['prefix_policy_minus_dense_hsc']['mean']:.6f}",
            flush=True,
        )

    split_hashes = {
        key: {row["provenance"][key] for row in rows}
        for key in (
            "adapt_parcel_ids_hash",
            "cert_parcel_ids_hash",
            "test_parcel_ids_hash",
        )
    }
    if any(len(values) != 1 for values in split_hashes.values()):
        raise ValueError("target parcel partitions differ across backbone seeds")
    payload = {
        "status": "COMPLETE",
        "experiment": "CatCrops adaptation-select then independent-certify",
        "protocol": {
            "backbone_seeds": expected_seeds,
            "frozen_hierarchy": "source confusion tree seed42",
            "fixed_policy_seed": 0,
            "n_adapt": N_ADAPT,
            "n_cert": N_CERT,
            "split_seed": SPLIT_SEED,
            "adaptation_risk_margin": ADAPT_RISK_MARGIN,
            "certification_rho": RHO,
            "certification_delta": DELTA,
            "offline_certification_multiplicity": 1,
            "prefix_certification_multiplicity": 12,
            "failure_behavior": "ROOT_fallback",
            "selection": "maximum adaptation AUCST subject to adaptation risk constraint",
            "fairness": "identical split, selection rule, and certification rule for policy and dense HSC",
        },
        "source_tree": tree_fingerprint(hierarchy),
        "source_tree_logits_hash": _file_sha256(
            args.tree_logits_dir / "validation_logits.npy"
        ),
        "summary": _summary(rows),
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
