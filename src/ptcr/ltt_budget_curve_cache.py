"""Target-label-budget curves from cached A'-LTT candidate metrics."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_occupancy_ltt import (
    RHO,
    _file_sha256,
    _fixed_random_partition,
    _ltt_certify,
    _ltt_certify_finite_population,
    _select_certified_max_utility,
)

DEFAULT_CACHE_NAME = "ap_ltt_candidate_metrics_split0.npz"
DEFAULT_SOURCE_NAME = "ap_ltt_fixed_split0.json"
DEFAULT_BUDGETS = (250, 500, 1_000, 2_000, 5_000)
RISK_BOUNDS = ("iid_hoeffding", "finite_population_serfling_remaining")


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def _evaluate_method_budget(
    loss: np.ndarray,
    utility: np.ndarray,
    grid: np.ndarray,
    population_idx: np.ndarray,
    *,
    n_cal: int,
    split_seed: int,
    risk_bound: str,
) -> dict[str, Any]:
    cal_idx, test_idx = _fixed_random_partition(population_idx, n_cal, split_seed)
    if risk_bound == "iid_hoeffding":
        certified, risk_hat = _ltt_certify(loss[:, cal_idx])
    elif risk_bound == "finite_population_serfling_remaining":
        certified, risk_hat = _ltt_certify_finite_population(
            loss[:, cal_idx], len(population_idx)
        )
    else:
        raise ValueError(f"unknown risk bound: {risk_bound}")
    selected = _select_certified_max_utility(
        certified, utility[:, cal_idx].mean(axis=1)
    )
    return {
        "n_test": len(test_idx),
        "certified_count": int(certified.sum()),
        "root_fallback": selected is None,
        "selected_value": None if selected is None else float(grid[selected]),
        "cal_risk": None if selected is None else float(risk_hat[selected]),
        "test_risk": 0.0 if selected is None else float(loss[selected, test_idx].mean()),
        "test_aucst": 0.0 if selected is None else float(utility[selected, test_idx].mean()),
        "test_risk_le_rho": selected is not None and float(loss[selected, test_idx].mean()) <= RHO,
    }


def evaluate_cache_budgets(
    cache_path: Path,
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
) -> list[dict[str, Any]]:
    """Evaluate nested target-calibration budgets for one model/region cache."""
    source_path = cache_path.parent / source_name
    source = _load_json(source_path)
    provenance = source.get("provenance")
    population = source.get("population")
    if not isinstance(provenance, dict) or not isinstance(population, dict):
        raise TypeError(f"source result lacks provenance/population: {source_path}")
    if population.get("mode") != "source_supported":
        raise ValueError(f"source result is not source_supported: {source_path}")
    cache_hash = _file_sha256(cache_path, 16)
    if provenance.get("candidate_cache_hash") != cache_hash:
        raise ValueError(f"cache/source hash mismatch: {cache_path}")

    rows: list[dict[str, Any]] = []
    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata.get("checkpoint_hash") != provenance.get("checkpoint_hash"):
            raise ValueError(f"cache/source checkpoint mismatch: {cache_path}")
        population_idx = np.flatnonzero(cache["source_supported"].astype(bool))
        for n_cal in budgets:
            if n_cal <= 0 or n_cal >= len(population_idx):
                raise ValueError(
                    f"invalid budget K={n_cal} for population N={len(population_idx)}: {cache_path}"
                )
            for risk_bound in RISK_BOUNDS:
                for method, loss_name, utility_name, grid_name in (
                    ("policy", "policy_wrong", "policy_aucst", "policy_grid"),
                    ("hsc", "hsc_wrong", "hsc_aucst", "hsc_grid"),
                ):
                    metrics = _evaluate_method_budget(
                        cache[loss_name],
                        cache[utility_name],
                        cache[grid_name],
                        population_idx,
                        n_cal=n_cal,
                        split_seed=int(provenance["split_seed"]),
                        risk_bound=risk_bound,
                    )
                    rows.append(
                        {
                            "region": source["region"],
                            "domain": str(source["region"])[:2],
                            "model_seed": int(provenance["model_seed"]),
                            "split_seed": int(provenance["split_seed"]),
                            "population_mode": "source_supported",
                            "n_population": len(population_idx),
                            "n_cal": n_cal,
                            "risk_bound": risk_bound,
                            "method": method,
                            "rho": RHO,
                            "checkpoint_hash": provenance["checkpoint_hash"],
                            "candidate_cache_hash": cache_hash,
                            **metrics,
                        }
                    )
    return rows


def _audit(rows: list[dict[str, Any]], budgets: tuple[int, ...]) -> None:
    regions = ("LV007", "LV003", "LV005", "LV008", "LV009", "EE001", "EE004", "EE008", "EE009")
    expected = {
        (region, seed, budget, bound, method)
        for region in regions
        for seed in (0, 1, 2)
        for budget in budgets
        for bound in RISK_BOUNDS
        for method in ("policy", "hsc")
    }
    keys = [
        (
            row["region"],
            row["model_seed"],
            row["n_cal"],
            row["risk_bound"],
            row["method"],
        )
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate budget-curve cells")
    if set(keys) != expected:
        raise ValueError(
            f"budget-curve matrix mismatch: missing={len(expected - set(keys))}, "
            f"extra={len(set(keys) - expected)}"
        )
    for row in rows:
        if not 0 <= float(row["test_risk"]) <= 1:
            raise ValueError(f"invalid test risk: {row}")
        if not 0 <= float(row["test_aucst"]) <= 1:
            raise ValueError(f"invalid test AUCST: {row}")


def _write(rows: list[dict[str, Any]], json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "budgets": list(DEFAULT_BUDGETS),
            "risk_bounds": list(RISK_BOUNDS),
            "nested_partition_seed": 0,
            "population_mode": "source_supported",
            "selection": "maximum_calibration_aucst_within_simultaneously_certified_grid",
        },
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fields = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--cache-name", default=DEFAULT_CACHE_NAME)
    parser.add_argument("--source-name", default=DEFAULT_SOURCE_NAME)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cache_paths = sorted(args.runs_root.rglob(args.cache_name))
    if len(cache_paths) != 27:
        raise ValueError(f"expected 27 candidate caches, found {len(cache_paths)}")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                evaluate_cache_budgets,
                path,
                source_name=args.source_name,
            ): path
            for path in cache_paths
        }
        for future in as_completed(futures):
            part = future.result()
            rows.extend(part)
            print(
                f"BUDGET_CURVE_DONE {part[0]['region']} seed{part[0]['model_seed']}",
                flush=True,
            )
    rows.sort(
        key=lambda row: (
            row["region"],
            row["model_seed"],
            row["n_cal"],
            row["risk_bound"],
            row["method"],
        )
    )
    _audit(rows, DEFAULT_BUDGETS)
    _write(rows, args.output_json, args.output_csv)
    print(f"BUDGET_CURVE_CACHE_AUDIT_PASS rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
