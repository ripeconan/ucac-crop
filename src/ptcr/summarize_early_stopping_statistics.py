"""Compare FIRMBOUND-CFL with source-selected official ECTS triggers."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.statistics import paired_cluster_bootstrap

_COSTS = (0.001, 0.005, 0.01)


def per_sample_flat_utility(
    predictions: np.ndarray, stop_index: np.ndarray, labels: np.ndarray, cost: float
) -> np.ndarray:
    predicted = np.asarray(predictions)
    stopped = np.asarray(stop_index)
    targets = np.asarray(labels)
    if predicted.shape != targets.shape or stopped.shape != targets.shape:
        raise ValueError("policy arrays and labels must have matching shapes")
    return -((predicted != targets).astype(np.float64) + cost * stopped)


def _select_ects(metrics: dict[str, Any], cost: float) -> str:
    key = str(cost)
    candidates = []
    for name, values in metrics["strategies"].items():
        if key not in values:
            continue
        candidates.append(
            (float(values[key]["validation"]["flat_bayes_risk"]), name)
        )
    if not candidates:
        raise RuntimeError(f"no ECTS strategy result for cost {cost}")
    return min(candidates)[1]


def _strata(values: np.ndarray, strata: np.ndarray) -> dict[str, dict[str, float | int]]:
    result = {}
    for level in np.unique(strata):
        mask = strata == level
        result[str(level)] = {"samples": int(mask.sum()), "mean": float(values[mask].mean())}
    return result


def _manifest_nuts3(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        return np.asarray([row["nuts3"] for row in csv.DictReader(handle)])


def summarize(
    stage_root: Path,
    euro_logits: dict[int, Path],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    runs: dict[str, Any] = {}
    pooled_inputs: dict[tuple[str, float], list[tuple[np.ndarray, np.ndarray]]] = {}
    reference: tuple[np.ndarray, ...] | None = None
    for model in ("transformer", "tempcnn", "gru"):
        for history in ("current_year", "two_year"):
            for run_seed in (42, 0, 7):
                name = f"{model}_{history}_seed{run_seed}"
                logits = stage_root / "catcrops_logits" / name
                ects = stage_root / "catcrops_ects" / name / "all"
                cfl = stage_root / "firmbound" / "catcrops" / name / "cfl"
                for marker in (
                    logits / "_SUCCESS",
                    ects / "artifacts" / "_SUCCESS",
                    cfl / "artifacts" / "_SUCCESS",
                ):
                    if not marker.is_file():
                        raise FileNotFoundError(marker)
                labels = np.load(logits / "target_test_labels.npy")
                regions = np.load(logits / "target_test_regions.npy")
                parcels = np.load(logits / "target_test_parcel_ids.npy")
                clusters = np.char.add(
                    np.char.add(regions.astype(str), "|"), parcels.astype(str)
                )
                current_reference = (labels, regions, parcels, clusters)
                if reference is None:
                    reference = tuple(np.asarray(value) for value in current_reference)
                elif not all(
                    np.array_equal(left, right)
                    for left, right in zip(reference[:3], current_reference[:3])
                ):
                    raise ValueError("CatCrops target order differs across policies")
                ects_metrics = json.loads(
                    (ects / "metrics.json").read_text(encoding="utf-8")
                )
                run_result: dict[str, Any] = {}
                for cost in _COSTS:
                    strategy = _select_ects(ects_metrics, cost)
                    tag = str(cost).replace(".", "p")
                    ects_prediction = np.load(
                        ects
                        / "artifacts"
                        / f"{strategy}_cost_{tag}_target_test_predictions.npy",
                        mmap_mode="r",
                    )
                    ects_stop = np.load(
                        ects
                        / "artifacts"
                        / f"{strategy}_cost_{tag}_target_test_stop_index.npy",
                        mmap_mode="r",
                    )
                    cfl_prediction = np.load(
                        cfl / "artifacts" / f"cost_{tag}_target_test_predictions.npy",
                        mmap_mode="r",
                    )
                    cfl_stop = np.load(
                        cfl / "artifacts" / f"cost_{tag}_target_test_stop_index.npy",
                        mmap_mode="r",
                    )
                    ects_utility = per_sample_flat_utility(
                        ects_prediction, ects_stop, labels, cost
                    )
                    cfl_utility = per_sample_flat_utility(
                        cfl_prediction, cfl_stop, labels, cost
                    )
                    difference = cfl_utility - ects_utility
                    cost_result: dict[str, Any] = {
                        "source_selected_ects_strategy": strategy,
                        "cfl_minus_ects_utility_mean": float(difference.mean()),
                        "utility_difference_by_class": _strata(difference, labels),
                        "utility_difference_by_region": _strata(difference, regions),
                    }
                    if model == "transformer":
                        cost_result["cfl_minus_ects_utility"] = paired_cluster_bootstrap(
                            cfl_utility,
                            ects_utility,
                            clusters,
                            replicates=replicates,
                            seed=seed,
                        )
                        pooled_inputs.setdefault((history, cost), []).append(
                            (cfl_utility, ects_utility)
                        )
                    run_result[str(cost)] = cost_result
                runs[name] = run_result
    assert reference is not None
    pooled: dict[str, Any] = {}
    for (history, cost), pieces in pooled_inputs.items():
        cfl = np.stack([values[0] for values in pieces]).mean(axis=0)
        ects = np.stack([values[1] for values in pieces]).mean(axis=0)
        pooled.setdefault(history, {})[str(cost)] = paired_cluster_bootstrap(
            cfl,
            ects,
            reference[3],
            replicates=replicates,
            seed=seed,
        )
    euro_runs: dict[str, Any] = {}
    euro_pooled: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {
        cost: [] for cost in _COSTS
    }
    euro_reference: tuple[np.ndarray, np.ndarray] | None = None
    for run_seed in (42, 0, 7):
        logits = euro_logits[run_seed]
        ects = stage_root / "euro_closed79" / f"transformer_seed{run_seed}" / "ects"
        cfl = (
            stage_root
            / "firmbound"
            / "euro_closed79"
            / f"transformer_seed{run_seed}"
            / "cfl"
        )
        for marker in (
            logits / "_SUCCESS",
            ects / "artifacts" / "_SUCCESS",
            cfl / "artifacts" / "_SUCCESS",
        ):
            if not marker.is_file():
                raise FileNotFoundError(marker)
        labels = np.load(logits / "target_test_labels.npy")
        nuts3 = _manifest_nuts3(logits / "target_test_manifest.csv")
        if euro_reference is None:
            euro_reference = (labels, nuts3)
        elif not np.array_equal(euro_reference[0], labels) or not np.array_equal(
            euro_reference[1], nuts3
        ):
            raise ValueError("EuroCrops target order differs across seeds")
        ects_metrics = json.loads((ects / "metrics.json").read_text(encoding="utf-8"))
        run_result = {}
        for cost in _COSTS:
            strategy = _select_ects(ects_metrics, cost)
            tag = str(cost).replace(".", "p")
            ects_utility = per_sample_flat_utility(
                np.load(
                    ects
                    / "artifacts"
                    / f"{strategy}_cost_{tag}_target_test_predictions.npy",
                    mmap_mode="r",
                ),
                np.load(
                    ects
                    / "artifacts"
                    / f"{strategy}_cost_{tag}_target_test_stop_index.npy",
                    mmap_mode="r",
                ),
                labels,
                cost,
            )
            cfl_utility = per_sample_flat_utility(
                np.load(
                    cfl / "artifacts" / f"cost_{tag}_target_test_predictions.npy",
                    mmap_mode="r",
                ),
                np.load(
                    cfl / "artifacts" / f"cost_{tag}_target_test_stop_index.npy",
                    mmap_mode="r",
                ),
                labels,
                cost,
            )
            run_result[str(cost)] = {
                "source_selected_ects_strategy": strategy,
                "cfl_minus_ects_utility": paired_cluster_bootstrap(
                    cfl_utility,
                    ects_utility,
                    nuts3,
                    replicates=replicates,
                    seed=seed,
                ),
            }
            euro_pooled[cost].append((cfl_utility, ects_utility))
        euro_runs[str(run_seed)] = run_result
    assert euro_reference is not None
    euro_seed_averaged = {}
    for cost, pieces in euro_pooled.items():
        cfl = np.stack([values[0] for values in pieces]).mean(axis=0)
        ects = np.stack([values[1] for values in pieces]).mean(axis=0)
        euro_seed_averaged[str(cost)] = paired_cluster_bootstrap(
            cfl,
            ects,
            euro_reference[1],
            replicates=replicates,
            seed=seed,
        )

    return {
        "schema_version": 1,
        "protocol": "source-selected official ECTS versus FIRMBOUND-CFL",
        "selection": "minimum source-validation flat Bayes risk for each cost",
        "positive_difference": "FIRMBOUND-CFL has lower per-sample error plus waiting cost",
        "cluster": "(region, parcel_id)",
        "replicates": replicates,
        "bootstrap_seed": seed,
        "catcrops_runs": runs,
        "catcrops_transformer_seed_averaged": pooled,
        "euro_closed79_runs": euro_runs,
        "euro_closed79_seed_averaged": euro_seed_averaged,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--euro-seed42-logits", type=Path, required=True)
    parser.add_argument("--euro-seed0-logits", type=Path, required=True)
    parser.add_argument("--euro-seed7-logits", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = summarize(
        args.stage_root,
        {
            42: args.euro_seed42_logits,
            0: args.euro_seed0_logits,
            7: args.euro_seed7_logits,
        },
        args.replicates,
        args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
