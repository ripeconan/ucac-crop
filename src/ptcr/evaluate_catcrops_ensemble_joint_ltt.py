"""Valid joint temperature/threshold LTT for fixed CatCrops seed ensembles."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.confusion_tree import build_confusion_tree, tree_fingerprint
from ptcr.diagnose_catcrops_posterior import (
    Cache,
    _assert_aligned,
    _load_cache,
    _mean_logits,
    _mean_probability_scores,
    _softmax,
)
from ptcr.eval_occupancy_ltt import DELTA, RHO, _fixed_random_partition
from ptcr.prefix_ltt_cache import prefix_loss_matrix
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    _trajectory_failure_metrics,
    hsc_independent_grid,
)

TEMPERATURE_GRID = np.asarray((0.5, 0.67, 0.8, 1.0, 1.25, 1.5), dtype=np.float64)


def certify_risks(risk: np.ndarray, *, n_cal: int, multiplicity: int) -> np.ndarray:
    values = np.asarray(risk, dtype=np.float64)
    if n_cal <= 0 or multiplicity <= 0:
        raise ValueError("n_cal and multiplicity must be positive")
    gap = np.maximum(RHO - values, 0.0)
    p_values = np.where(values < RHO, np.exp(-2.0 * n_cal * gap**2), 1.0)
    return p_values <= DELTA / multiplicity


def _selected_test_result(
    hierarchy: Any,
    nodes: np.ndarray,
    aucst: np.ndarray,
    wrong: np.ndarray,
    labels: np.ndarray,
    test_idx: np.ndarray,
    selected: int | None,
    temperature: float | None,
    cal_risk: float | list[float] | None,
) -> dict[str, Any]:
    if selected is None:
        trajectory = np.zeros((len(test_idx), nodes.shape[2]), dtype=np.uint16)
        test_aucst = np.zeros(len(test_idx), dtype=np.float64)
        test_wrong = np.zeros(len(test_idx), dtype=np.float64)
        parameter: dict[str, float] | str = "ROOT_fallback"
    else:
        trajectory = nodes[selected, test_idx]
        test_aucst = aucst[selected, test_idx].astype(np.float64)
        test_wrong = wrong[selected, test_idx].astype(np.float64)
        parameter = {
            "temperature": float(temperature),
            "hsc_threshold": float(DENSE_HSC_GRID[selected]),
        }
    return {
        "selected": parameter,
        "selected_cal_risk": cal_risk,
        "test_aucst": float(test_aucst.mean()),
        "test_wrong": float(test_wrong.mean()),
        "failure": _trajectory_failure_metrics(hierarchy, trajectory, labels[test_idx]),
    }


def _evaluate_family(
    hierarchy: Any,
    scores: np.ndarray,
    labels: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    total_candidates = len(TEMPERATURE_GRID) * len(DENSE_HSC_GRID)
    total_prefix_cells = total_candidates * scores.shape[1]
    best_offline: tuple[float, float, int] | None = None
    best_prefix: tuple[float, float, int, list[float]] | None = None
    offline_certified_count = 0
    prefix_certified_count = 0
    per_temperature: list[dict[str, Any]] = []

    for temperature in TEMPERATURE_GRID:
        posterior = _softmax(scores, float(temperature))
        independent = hsc_independent_grid(hierarchy, posterior, DENSE_HSC_GRID)
        nodes, aucst, wrong = _project_and_metrics(hierarchy, independent, labels)
        cal_utility = aucst[:, cal_idx].mean(axis=1)
        offline_risk = wrong[:, cal_idx].mean(axis=1)
        offline_safe = certify_risks(
            offline_risk, n_cal=len(cal_idx), multiplicity=total_candidates
        )
        offline_certified_count += int(offline_safe.sum())
        if offline_safe.any():
            selected = int(np.argmax(np.where(offline_safe, cal_utility, -np.inf)))
            candidate = (float(cal_utility[selected]), float(temperature), selected)
            if best_offline is None or candidate[0] > best_offline[0]:
                best_offline = candidate

        prefix_loss = prefix_loss_matrix(hierarchy, nodes, labels)
        prefix_risk = prefix_loss[:, cal_idx].mean(axis=1)
        prefix_cells = certify_risks(
            prefix_risk,
            n_cal=len(cal_idx),
            multiplicity=total_prefix_cells,
        )
        prefix_safe = prefix_cells.all(axis=1)
        prefix_certified_count += int(prefix_safe.sum())
        if prefix_safe.any():
            selected = int(np.argmax(np.where(prefix_safe, cal_utility, -np.inf)))
            candidate_prefix = (
                float(cal_utility[selected]),
                float(temperature),
                selected,
                prefix_risk[selected].tolist(),
            )
            if best_prefix is None or candidate_prefix[0] > best_prefix[0]:
                best_prefix = candidate_prefix
        per_temperature.append(
            {
                "temperature": float(temperature),
                "offline_certified_candidates": int(offline_safe.sum()),
                "prefix_certified_candidates": int(prefix_safe.sum()),
                "minimum_offline_cal_risk": float(offline_risk.min()),
                "minimum_max_prefix_cal_risk": float(prefix_risk.max(axis=1).min()),
            }
        )
        del posterior, independent, prefix_loss, prefix_risk
        gc.collect()

    selected_temperatures = {value[1] for value in (best_offline, best_prefix) if value is not None}
    selected_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for temperature in selected_temperatures:
        posterior = _softmax(scores, temperature)
        independent = hsc_independent_grid(hierarchy, posterior, DENSE_HSC_GRID)
        selected_cache[temperature] = _project_and_metrics(hierarchy, independent, labels)

    if best_offline is None:
        empty_nodes = np.zeros((1, len(labels), scores.shape[1]), dtype=np.uint16)
        empty = np.zeros((1, len(labels)), dtype=np.float32)
        offline = _selected_test_result(
            hierarchy, empty_nodes, empty, empty, labels, test_idx, None, None, None
        )
    else:
        _utility, temperature, selected = best_offline
        nodes, aucst, wrong = selected_cache[temperature]
        offline_risk = wrong[:, cal_idx].mean(axis=1)
        offline = _selected_test_result(
            hierarchy,
            nodes,
            aucst,
            wrong,
            labels,
            test_idx,
            selected,
            temperature,
            float(offline_risk[selected]),
        )

    if best_prefix is None:
        empty_nodes = np.zeros((1, len(labels), scores.shape[1]), dtype=np.uint16)
        empty = np.zeros((1, len(labels)), dtype=np.float32)
        prefix = _selected_test_result(
            hierarchy, empty_nodes, empty, empty, labels, test_idx, None, None, None
        )
        prefix["test_prefix_risk"] = [0.0] * scores.shape[1]
        prefix["test_all_prefix_risk_le_rho"] = True
    else:
        _utility, temperature, selected, selected_cal_prefix = best_prefix
        nodes, aucst, wrong = selected_cache[temperature]
        prefix = _selected_test_result(
            hierarchy,
            nodes,
            aucst,
            wrong,
            labels,
            test_idx,
            selected,
            temperature,
            selected_cal_prefix,
        )
        selected_prefix_loss = prefix_loss_matrix(
            hierarchy, nodes[selected : selected + 1], labels
        )[0]
        test_prefix_risk = selected_prefix_loss[test_idx].mean(axis=0)
        prefix["test_prefix_risk"] = test_prefix_risk.tolist()
        prefix["test_all_prefix_risk_le_rho"] = bool(np.all(test_prefix_risk <= RHO))

    offline["joint_certified_candidates"] = offline_certified_count
    prefix["joint_certified_candidates"] = prefix_certified_count
    return {
        "offline_mean_risk_ltt": offline,
        "prefix_uniform_ltt": prefix,
        "per_temperature_audit": per_temperature,
    }


def evaluate(caches: list[Cache], *, n_cal: int, split_seed: int) -> dict[str, Any]:
    _assert_aligned(caches)
    caches = sorted(caches, key=lambda cache: cache.seed)
    reference = caches[0]
    target_population = np.flatnonzero(reference.target_mask)
    cal_idx, test_idx = _fixed_random_partition(
        np.arange(len(target_population), dtype=np.int64), n_cal, split_seed
    )
    labels = reference.target_labels[target_population]
    families = {
        "ensemble_logit_mean": (
            _mean_logits(caches, "validation"),
            _mean_logits(caches, "target")[target_population],
        ),
        "ensemble_probability_mean": (
            _mean_probability_scores(caches, "validation"),
            _mean_probability_scores(caches, "target")[target_population],
        ),
    }
    results = []
    for name, (validation_scores, target_scores) in families.items():
        hierarchy = build_confusion_tree(
            _softmax(validation_scores), reference.validation_labels, early_fraction=0.5
        )
        results.append(
            {
                "name": name,
                "tree": tree_fingerprint(hierarchy),
                **_evaluate_family(hierarchy, target_scores, labels, cal_idx, test_idx),
            }
        )
        gc.collect()
    return {
        "audit_status": "PASS",
        "step": "catcrops_seed_ensemble_joint_temperature_threshold_ltt",
        "dataset": "CatCrops_2022_to_2023",
        "protocol": {
            "backbone_seeds": [cache.seed for cache in caches],
            "temperature_grid": TEMPERATURE_GRID.tolist(),
            "hsc_threshold_grid": DENSE_HSC_GRID.tolist(),
            "offline_multiplicity": len(TEMPERATURE_GRID) * len(DENSE_HSC_GRID),
            "prefix_multiplicity": len(TEMPERATURE_GRID)
            * len(DENSE_HSC_GRID)
            * reference.target_scores.shape[1],
            "n_cal": len(cal_idx),
            "n_test": len(test_idx),
            "split_seed": split_seed,
            "validity": (
                "temperature and HSC threshold form one predeclared finite family; "
                "Bonferroni LTT covers joint target-calibration selection"
            ),
            "scope": "development pressure test; target test is not clean confirmatory",
        },
        "families": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", action="append", nargs=2, metavar=("SEED", "PATH"), required=True
    )
    parser.add_argument("--n-cal", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        [_load_cache(int(seed), Path(path)) for seed, path in args.cache],
        n_cal=args.n_cal,
        split_seed=args.split_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output)}))


if __name__ == "__main__":
    main()
