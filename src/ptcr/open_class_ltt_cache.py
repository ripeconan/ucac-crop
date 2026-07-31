"""Source-supported versus target-only sensitivity from cached LTT candidates."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_occupancy_ltt import _file_sha256, _fixed_random_partition
from ptcr.spatial_ltt_cache import _grid_index

DEFAULT_CACHE_NAME = "ap_ltt_candidate_metrics_split0.npz"
DEFAULT_SOURCE_NAME = "ap_ltt_all_target_split0.json"


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def _group_metrics(
    wrong: np.ndarray,
    aucst: np.ndarray,
    selected: int | None,
    indices: np.ndarray,
) -> dict[str, Any]:
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        return {"n": 0, "wrong": None, "aucst": None}
    if selected is None:
        return {"n": len(indices), "wrong": 0.0, "aucst": 0.0}
    return {
        "n": len(indices),
        "wrong": float(wrong[selected, indices].mean()),
        "aucst": float(aucst[selected, indices].mean()),
    }


def analyze_cache(
    cache_path: Path,
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
) -> dict[str, Any]:
    source_path = cache_path.parent / source_name
    source = _load_json(source_path)
    provenance = source.get("provenance")
    population = source.get("population")
    if not isinstance(provenance, dict) or not isinstance(population, dict):
        raise TypeError(f"source result lacks provenance/population: {source_path}")
    if population.get("mode") != "all_target":
        raise ValueError(f"source result is not all_target: {source_path}")
    cache_hash = _file_sha256(cache_path, 16)
    if provenance.get("candidate_cache_hash") != cache_hash:
        raise ValueError(f"cache/source hash mismatch: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as cache:
        n = len(cache["source_supported"])
        _, test_idx = _fixed_random_partition(
            np.arange(n),
            n_cal=int(source["n_cal"]),
            split_seed=int(provenance["split_seed"]),
        )
        supported = cache["source_supported"].astype(bool)
        supported_idx = test_idx[supported[test_idx]]
        target_only_idx = test_idx[~supported[test_idx]]
        selections = {
            "policy": _grid_index(
                cache["policy_grid"], source["policy"]["sel_bias"], "bias"
            ),
            "hsc": _grid_index(
                cache["hsc_grid"], source["hsc"]["sel_theta"], "theta"
            ),
        }

        methods: dict[str, Any] = {}
        for method_name, wrong_name, aucst_name in (
            ("policy", "policy_wrong", "policy_aucst"),
            ("hsc", "hsc_wrong", "hsc_aucst"),
        ):
            selected = selections[method_name]
            wrong = cache[wrong_name]
            aucst = cache[aucst_name]
            methods[method_name] = {
                "root_fallback": selected is None,
                "all_target": _group_metrics(wrong, aucst, selected, test_idx),
                "source_supported": _group_metrics(wrong, aucst, selected, supported_idx),
                "target_only": _group_metrics(wrong, aucst, selected, target_only_idx),
            }

    for method_name, method in methods.items():
        aggregate = method["all_target"]
        reported = source[method_name]
        if not np.isclose(aggregate["wrong"], reported["test_wrong"], atol=1e-12):
            raise ValueError(f"cache/source wrong metric mismatch: {source_path}")
        if not np.isclose(aggregate["aucst"], reported["test_aucst"], atol=1e-12):
            raise ValueError(f"cache/source AUCST metric mismatch: {source_path}")

    return {
        "region": source["region"],
        "domain": str(source["region"])[:2],
        "model_seed": int(provenance["model_seed"]),
        "split_seed": int(provenance["split_seed"]),
        "n_cal": int(source["n_cal"]),
        "population_mode": "all_target",
        "target_only_hcats": population.get("target_only_hcats", []),
        "candidate_cache_hash": cache_hash,
        "checkpoint_hash": provenance["checkpoint_hash"],
        "methods": methods,
    }


def _flatten(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        for method_name, method in result["methods"].items():
            for group in ("all_target", "source_supported", "target_only"):
                rows.append(
                    {
                        "region": result["region"],
                        "domain": result["domain"],
                        "model_seed": result["model_seed"],
                        "split_seed": result["split_seed"],
                        "method": method_name,
                        "root_fallback": method["root_fallback"],
                        "group": group,
                        **method[group],
                    }
                )
    return rows


def _audit(results: list[dict[str, Any]]) -> None:
    regions = (
        "LV007", "LV003", "LV005", "LV008", "LV009",
        "EE001", "EE004", "EE008", "EE009",
    )
    expected = {(region, seed) for region in regions for seed in (0, 1, 2)}
    keys = [(result["region"], result["model_seed"]) for result in results]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("open-class sensitivity result matrix is not 9 regions x 3 seeds")
    for region in regions:
        counts = {
            result["methods"]["policy"]["target_only"]["n"]
            for result in results
            if result["region"] == region
        }
        if len(counts) != 1:
            raise ValueError(f"{region}: target-only test count differs across seeds")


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
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(analyze_cache, path, source_name=args.source_name): path
            for path in cache_paths
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"OPEN_CLASS_DONE {result['region']} seed{result['model_seed']}", flush=True)
    results.sort(key=lambda result: (result["region"], result["model_seed"]))
    _audit(results)
    rows = _flatten(results)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps({"results": results, "rows": rows}, indent=2), encoding="utf-8"
    )
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"OPEN_CLASS_CACHE_AUDIT_PASS cells={len(results)} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
