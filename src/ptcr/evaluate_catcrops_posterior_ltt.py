"""LTT audit for calibrated CatCrops posteriors and fixed seed ensembles."""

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
    fit_temperature,
)
from ptcr.eval_occupancy_ltt import (
    DELTA,
    RHO,
    _fixed_random_partition,
    _ltt_certify,
    _paired_bootstrap_mean_ci,
)
from ptcr.prefix_ltt_cache import _method as _prefix_method
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    _selected_result,
    hsc_independent_grid,
)


def certification_risk_cutoff(candidates: int, n_cal: int) -> float:
    """Largest empirical risk that can pass the Hoeffding-Bonferroni test."""

    if candidates <= 0 or n_cal <= 0:
        raise ValueError("candidates and n_cal must be positive")
    return float(RHO - np.sqrt(np.log(candidates / DELTA) / (2.0 * n_cal)))


def _offline_audit(
    wrong: np.ndarray,
    aucst: np.ndarray,
    cal_idx: np.ndarray,
) -> dict[str, Any]:
    certified, cal_risk = _ltt_certify(wrong[:, cal_idx])
    cal_utility = aucst[:, cal_idx].mean(axis=1)
    utility_best = int(np.argmax(cal_utility))
    risk_best = int(np.argmin(cal_risk))
    return {
        "certified_candidates": int(certified.sum()),
        "required_cal_risk_at_most": certification_risk_cutoff(len(wrong), len(cal_idx)),
        "minimum_cal_risk": float(cal_risk[risk_best]),
        "minimum_risk_parameter": float(DENSE_HSC_GRID[risk_best]),
        "unconstrained_best_cal_utility": float(cal_utility[utility_best]),
        "unconstrained_best_parameter": float(DENSE_HSC_GRID[utility_best]),
        "unconstrained_best_cal_risk": float(cal_risk[utility_best]),
    }


def _evaluate_variant(
    hierarchy: Any,
    scores: np.ndarray,
    labels: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    temperature: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    posteriors = _softmax(scores, temperature)
    independent = hsc_independent_grid(hierarchy, posteriors, DENSE_HSC_GRID)
    nodes, aucst, wrong = _project_and_metrics(hierarchy, independent, labels)
    offline, selected = _selected_result(
        hierarchy,
        nodes,
        aucst,
        wrong,
        DENSE_HSC_GRID.tolist(),
        cal_idx,
        test_idx,
        labels,
    )
    offline_test = (
        np.zeros(len(test_idx), dtype=np.float64)
        if selected is None
        else aucst[selected, test_idx].astype(np.float64)
    )
    prefix, _prefix_selected, prefix_test = _prefix_method(
        hierarchy,
        nodes,
        aucst,
        DENSE_HSC_GRID.tolist(),
        labels,
        cal_idx,
        test_idx,
    )
    result = {
        "temperature": temperature,
        "offline_mean_risk_ltt": offline,
        "prefix_uniform_ltt": prefix,
        "offline_certificate_audit": _offline_audit(wrong, aucst, cal_idx),
    }
    return result, offline_test, prefix_test


def evaluate(caches: list[Cache], *, n_cal: int, split_seed: int) -> dict[str, Any]:
    _assert_aligned(caches)
    caches = sorted(caches, key=lambda cache: cache.seed)
    reference = caches[0]
    target_population = np.flatnonzero(reference.target_mask)
    cal_idx, test_idx = _fixed_random_partition(
        np.arange(len(target_population), dtype=np.int64), n_cal, split_seed
    )
    labels = reference.target_labels[target_population]

    families: list[tuple[str, list[int], str, np.ndarray, np.ndarray]] = []
    for cache in caches:
        families.append(
            (
                f"seed{cache.seed}",
                [cache.seed],
                "single_backbone_logits",
                np.asarray(cache.validation_scores),
                np.asarray(cache.target_scores)[target_population],
            )
        )
    families.extend(
        [
            (
                "ensemble_logit_mean",
                [cache.seed for cache in caches],
                "arithmetic_mean_logits",
                _mean_logits(caches, "validation"),
                _mean_logits(caches, "target")[target_population],
            ),
            (
                "ensemble_probability_mean",
                [cache.seed for cache in caches],
                "arithmetic_mean_probabilities_then_log",
                _mean_probability_scores(caches, "validation"),
                _mean_probability_scores(caches, "target")[target_population],
            ),
        ]
    )

    rows: list[dict[str, Any]] = []
    test_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, seeds, aggregation, validation_scores, target_scores in families:
        raw_tree = build_confusion_tree(
            _softmax(validation_scores), reference.validation_labels, early_fraction=0.5
        )
        source_temperature, source_fit_nll = fit_temperature(
            validation_scores, reference.validation_labels
        )
        for calibration, temperature in (
            ("raw", 1.0),
            ("source_temperature", source_temperature),
        ):
            variant, offline_test, prefix_test = _evaluate_variant(
                raw_tree, target_scores, labels, cal_idx, test_idx, temperature
            )
            key = f"{name}__{calibration}"
            rows.append(
                {
                    "name": key,
                    "member_seeds": seeds,
                    "aggregation": aggregation,
                    "calibration": calibration,
                    "source_temperature_fit_nll": (
                        source_fit_nll if calibration == "source_temperature" else None
                    ),
                    "tree": tree_fingerprint(raw_tree),
                    **variant,
                }
            )
            test_values[key] = (offline_test, prefix_test)
            gc.collect()

    comparisons: list[dict[str, Any]] = []
    for name, _seeds, _aggregation, _validation_scores, _target_scores in families:
        raw_key = f"{name}__raw"
        scaled_key = f"{name}__source_temperature"
        for estimand, index in (("offline_mean_risk", 0), ("prefix_uniform", 1)):
            mean, low, high = _paired_bootstrap_mean_ci(
                test_values[scaled_key][index] - test_values[raw_key][index]
            )
            comparisons.append(
                {
                    "left": scaled_key,
                    "right": raw_key,
                    "estimand": estimand,
                    "mean": mean,
                    "ci95": [low, high],
                }
            )

    return {
        "audit_status": "PASS",
        "step": "catcrops_posterior_and_seed_ensemble_ltt",
        "dataset": "CatCrops_2022_to_2023",
        "protocol": {
            "n_target_population": len(target_population),
            "n_cal": len(cal_idx),
            "n_test": len(test_idx),
            "split_seed": split_seed,
            "rho": RHO,
            "delta": DELTA,
            "candidate_grid": DENSE_HSC_GRID.tolist(),
            "tree": "built from raw source-validation posterior and frozen within each family",
            "calibration": "source-validation scalar temperature only; fixed before target LTT",
            "scope": "development pressure test; target test is not clean confirmatory",
        },
        "variants": rows,
        "source_temperature_minus_raw": comparisons,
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
