"""Diagnose confusion-tree instability and source-only tree selection."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.confusion_tree import FlatLabelTree, build_confusion_tree, tree_fingerprint
from ptcr.diagnose_catcrops_posterior import (
    Cache,
    _assert_aligned,
    _load_cache,
    _mean_logits,
    _mean_probability_scores,
    _softmax,
    fit_temperature,
)
from ptcr.eval_occupancy_ltt import _fixed_random_partition
from ptcr.evaluate_catcrops_posterior_ltt import _evaluate_variant
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    hsc_independent_grid,
)

SOURCE_TEMPERATURE_GRID = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5)


def _clades(tree: FlatLabelTree) -> set[tuple[int, ...]]:
    result: set[tuple[int, ...]] = set()
    for descendants in np.asarray(tree.descendants):
        members = tuple(np.flatnonzero(descendants).tolist())
        if 1 < len(members) < tree.n_classes:
            result.add(members)
    return result


def tree_clade_similarity(left: FlatLabelTree, right: FlatLabelTree) -> dict[str, Any]:
    if left.n_classes != right.n_classes:
        raise ValueError("trees must have the same leaf classes")
    left_clades = _clades(left)
    right_clades = _clades(right)
    union = left_clades | right_clades
    intersection = left_clades & right_clades
    return {
        "left_clades": len(left_clades),
        "right_clades": len(right_clades),
        "shared_clades": len(intersection),
        "symmetric_difference": len(left_clades ^ right_clades),
        "jaccard": float(len(intersection) / len(union)) if union else 1.0,
    }


def _source_best(
    tree: FlatLabelTree,
    scores: np.ndarray,
    labels: np.ndarray,
    temperature: float,
) -> dict[str, Any]:
    posterior = _softmax(scores, temperature)
    independent = hsc_independent_grid(tree, posterior, DENSE_HSC_GRID)
    _nodes, aucst, wrong = _project_and_metrics(tree, independent, labels)
    risk = wrong.mean(axis=1)
    utility = aucst.mean(axis=1)
    feasible = risk <= 0.10 + 1e-12
    if not feasible.any():
        return {
            "selected": "ROOT_fallback",
            "feasible_candidates": 0,
            "risk": 0.0,
            "aucst": 0.0,
        }
    selected = int(np.argmax(np.where(feasible, utility, -np.inf)))
    return {
        "selected": float(DENSE_HSC_GRID[selected]),
        "feasible_candidates": int(feasible.sum()),
        "risk": float(risk[selected]),
        "aucst": float(utility[selected]),
    }


def diagnose(caches: list[Cache], *, n_cal: int, split_seed: int) -> dict[str, Any]:
    _assert_aligned(caches)
    caches = sorted(caches, key=lambda cache: cache.seed)
    reference = caches[0]
    validation_labels = reference.validation_labels
    trees = {
        f"seed{cache.seed}_tree": build_confusion_tree(
            _softmax(cache.validation_scores), validation_labels, early_fraction=0.5
        )
        for cache in caches
    }
    ensemble_validation = {
        "ensemble_logit_mean": _mean_logits(caches, "validation"),
        "ensemble_probability_mean": _mean_probability_scores(caches, "validation"),
    }
    trees["ensemble_tree"] = build_confusion_tree(
        _softmax(ensemble_validation["ensemble_logit_mean"]),
        validation_labels,
        early_fraction=0.5,
    )

    pairwise: list[dict[str, Any]] = []
    tree_names = list(trees)
    for left_index, left_name in enumerate(tree_names):
        for right_name in tree_names[left_index + 1 :]:
            pairwise.append(
                {
                    "left": left_name,
                    "right": right_name,
                    **tree_clade_similarity(trees[left_name], trees[right_name]),
                }
            )

    target_population = np.flatnonzero(reference.target_mask)
    cal_idx, test_idx = _fixed_random_partition(
        np.arange(len(target_population), dtype=np.int64), n_cal, split_seed
    )
    target_labels = reference.target_labels[target_population]
    ensemble_target = {
        "ensemble_logit_mean": _mean_logits(caches, "target")[target_population],
        "ensemble_probability_mean": _mean_probability_scores(caches, "target")[target_population],
    }

    variants: list[dict[str, Any]] = []
    for family_name, validation_scores in ensemble_validation.items():
        target_scores = ensemble_target[family_name]
        source_temperature, source_fit_nll = fit_temperature(validation_scores, validation_labels)
        for calibration, temperature in (
            ("raw", 1.0),
            ("source_temperature", source_temperature),
        ):
            candidates = []
            for tree_name, tree in trees.items():
                candidates.append(
                    {
                        "tree": tree_name,
                        **_source_best(tree, validation_scores, validation_labels, temperature),
                    }
                )
                gc.collect()
            selected_source = max(candidates, key=lambda value: value["aucst"])
            selected_tree = trees[selected_source["tree"]]
            target_result, _offline_test, _prefix_test = _evaluate_variant(
                selected_tree,
                target_scores,
                target_labels,
                cal_idx,
                test_idx,
                temperature,
            )
            variants.append(
                {
                    "name": f"{family_name}__{calibration}",
                    "temperature": temperature,
                    "source_temperature_fit_nll": (
                        source_fit_nll if calibration == "source_temperature" else None
                    ),
                    "source_tree_candidates": candidates,
                    "source_selected_tree": selected_source,
                    "selected_tree_fingerprint": tree_fingerprint(selected_tree),
                    "target_ltt": target_result,
                }
            )
            gc.collect()

        risk_utility_candidates = []
        for temperature in SOURCE_TEMPERATURE_GRID:
            for tree_name, tree in trees.items():
                risk_utility_candidates.append(
                    {
                        "tree": tree_name,
                        "temperature": temperature,
                        **_source_best(tree, validation_scores, validation_labels, temperature),
                    }
                )
                gc.collect()
        selected_source = max(risk_utility_candidates, key=lambda value: value["aucst"])
        selected_tree = trees[selected_source["tree"]]
        target_result, _offline_test, _prefix_test = _evaluate_variant(
            selected_tree,
            target_scores,
            target_labels,
            cal_idx,
            test_idx,
            selected_source["temperature"],
        )
        variants.append(
            {
                "name": f"{family_name}__source_risk_utility_temperature",
                "temperature": selected_source["temperature"],
                "source_temperature_grid": list(SOURCE_TEMPERATURE_GRID),
                "source_temperature_fit_nll": None,
                "source_tree_temperature_candidates": risk_utility_candidates,
                "source_selected_tree": selected_source,
                "selected_tree_fingerprint": tree_fingerprint(selected_tree),
                "target_ltt": target_result,
            }
        )
        gc.collect()

    return {
        "audit_status": "PASS",
        "step": "catcrops_confusion_tree_seed_stability",
        "dataset": "CatCrops_2022_to_2023",
        "protocol": {
            "tree_candidates": tree_names,
            "tree_selection": (
                "maximum empirical source-validation HSC AUCST subject to source risk<=0.10; "
                "target labels are not used for tree selection"
            ),
            "risk_utility_temperature_grid": list(SOURCE_TEMPERATURE_GRID),
            "target_ltt_n_cal": len(cal_idx),
            "target_ltt_n_test": len(test_idx),
            "target_ltt_split_seed": split_seed,
            "scope": "development diagnostic; target test is not clean confirmatory",
        },
        "trees": {
            name: {"fingerprint": tree_fingerprint(tree), "clades": len(_clades(tree))}
            for name, tree in trees.items()
        },
        "pairwise_clade_similarity": pairwise,
        "ensemble_variants": variants,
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
    result = diagnose(
        [_load_cache(int(seed), Path(path)) for seed, path in args.cache],
        n_cal=args.n_cal,
        split_seed=args.split_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output)}))


if __name__ == "__main__":
    main()
