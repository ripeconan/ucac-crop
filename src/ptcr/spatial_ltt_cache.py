"""Paired spatial-block utility analysis from cached A'-LTT candidates."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_occupancy_ltt import _file_sha256, _fixed_random_partition, _safe_output_path

DEFAULT_CACHE_NAME = "ap_ltt_candidate_metrics_split0.npz"
DEFAULT_SOURCE_NAME = "ap_ltt_finite_population_split0.json"
DEFAULT_OUTPUT_NAME = "ap_ltt_spatial_utility_split0.json"
BLOCK_SIZES_M = (5_000, 10_000, 20_000)
N_BOOTSTRAP = 2_000
BOOTSTRAP_SEED = 20_260_728
MIN_BLOCKS_FOR_CI = 20


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def _project_epsg3035(centers_latlon: np.ndarray) -> np.ndarray:
    """Project dataset-order (latitude, longitude) centers to ETRS89/LAEA Europe."""
    centers = np.asarray(centers_latlon, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("centers_latlon must have shape [N, 2]")
    lat = centers[:, 0]
    lon = centers[:, 1]
    if not np.all(np.isfinite(centers)):
        raise ValueError("parcel centers contain non-finite coordinates")
    if np.any((lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)):
        raise ValueError("parcel centers are outside latitude/longitude bounds")
    try:
        from pyproj import Transformer
    except ImportError as exc:  # pragma: no cover - environment failure path
        raise RuntimeError("spatial analysis requires pyproj>=3.7") from exc
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = transformer.transform(lon, lat)
    projected = np.column_stack([x, y])
    if not np.all(np.isfinite(projected)):
        raise ValueError("EPSG:3035 projection produced non-finite coordinates")
    return projected


def _fixed_grid_blocks(projected_xy: np.ndarray, block_size_m: int) -> np.ndarray:
    """Return integer block coordinates using the fixed EPSG:3035 origin."""
    xy = np.asarray(projected_xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0:
        raise ValueError("projected_xy must be a non-empty [N, 2] array")
    if block_size_m <= 0:
        raise ValueError("block_size_m must be positive")
    return np.floor(xy / block_size_m).astype(np.int64)


def _paired_spatial_block_bootstrap(
    values: np.ndarray,
    block_coordinates: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    min_blocks_for_ci: int = MIN_BLOCKS_FOR_CI,
) -> dict[str, Any]:
    """Bootstrap paired parcel differences by resampling whole spatial blocks."""
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(block_coordinates, dtype=np.int64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("values must be a non-empty vector")
    if blocks.shape != (len(values), 2):
        raise ValueError("block_coordinates must have shape [len(values), 2]")
    if not np.all(np.isfinite(values)):
        raise ValueError("values contain non-finite entries")
    if n_bootstrap <= 0 or min_blocks_for_ci <= 0:
        raise ValueError("bootstrap and minimum-block counts must be positive")

    _, inverse = np.unique(blocks, axis=0, return_inverse=True)
    n_blocks = int(inverse.max()) + 1
    block_counts = np.bincount(inverse, minlength=n_blocks).astype(np.int64)
    block_sums = np.bincount(inverse, weights=values, minlength=n_blocks)
    result: dict[str, Any] = {
        "n_parcels": len(values),
        "n_blocks": n_blocks,
        "block_parcels_min": int(block_counts.min()),
        "block_parcels_median": float(np.median(block_counts)),
        "block_parcels_max": int(block_counts.max()),
        "delta_aucst_mean": float(values.mean()),
        "delta_aucst_ci95": None,
        "ci_reported": False,
        "ci_excludes_zero": None,
    }
    if n_blocks < min_blocks_for_ci:
        return result

    rng = np.random.default_rng(seed)
    replicate_means = np.empty(n_bootstrap, dtype=np.float64)
    batch_size = 200
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        draws = rng.integers(0, n_blocks, size=(stop - start, n_blocks))
        sampled_sums = block_sums[draws].sum(axis=1)
        sampled_counts = block_counts[draws].sum(axis=1)
        replicate_means[start:stop] = sampled_sums / sampled_counts
    low, high = np.quantile(replicate_means, [0.025, 0.975])
    result.update(
        {
            "delta_aucst_ci95": [float(low), float(high)],
            "ci_reported": True,
            "ci_excludes_zero": bool(low > 0 or high < 0),
        }
    )
    return result


def _grid_index(grid: np.ndarray, selected: Any, field: str) -> int | None:
    if selected == "ROOT_fallback":
        return None
    if isinstance(selected, bool) or not isinstance(selected, (int, float)):
        raise TypeError(f"invalid selected {field}: {selected!r}")
    matches = np.flatnonzero(np.isclose(grid.astype(float), float(selected), atol=1e-12))
    if len(matches) != 1:
        raise ValueError(f"selected {field}={selected!r} is not unique in candidate grid")
    return int(matches[0])


def analyze_cache(
    cache_path: Path,
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
    output_name: str = DEFAULT_OUTPUT_NAME,
) -> Path:
    """Create paired 5/10/20-km block-bootstrap results for one run."""
    source_path = cache_path.parent / source_name
    source = _load_json(source_path)
    provenance = source.get("provenance")
    population = source.get("population")
    if not isinstance(provenance, dict) or not isinstance(population, dict):
        raise TypeError(f"source result lacks provenance/population: {source_path}")
    if source.get("protocol", {}).get("risk_bound") != "finite_population_serfling_remaining":
        raise ValueError(f"source is not the finite-population result: {source_path}")
    if population.get("mode") != "source_supported":
        raise ValueError(f"source result is not source_supported: {source_path}")

    cache_hash = _file_sha256(cache_path, 16)
    if provenance.get("candidate_cache_hash") != cache_hash:
        raise ValueError(f"cache/source hash mismatch: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        if metadata.get("checkpoint_hash") != provenance.get("checkpoint_hash"):
            raise ValueError(f"cache/source checkpoint mismatch: {cache_path}")
        if metadata.get("split_file_hash") != provenance.get("split_file_hash"):
            raise ValueError(f"cache/source split mismatch: {cache_path}")

        parcel_ids = cache["parcel_ids"].astype(str).tolist()
        source_supported = cache["source_supported"].astype(bool)
        population_idx = np.flatnonzero(source_supported)
        _, test_idx = _fixed_random_partition(
            population_idx,
            n_cal=int(source["n_cal"]),
            split_seed=int(provenance["split_seed"]),
        )
        if len(test_idx) != int(source["n_test_evaluated"]):
            raise ValueError(f"source/cache test-size mismatch: {cache_path}")

        policy_idx = _grid_index(cache["policy_grid"], source["policy"]["sel_bias"], "bias")
        hsc_idx = _grid_index(cache["hsc_grid"], source["hsc"]["sel_theta"], "theta")
        scales: dict[str, Any] = {}
        fallback = policy_idx is None or hsc_idx is None
        if not fallback:
            delta = cache["policy_aucst"][policy_idx, test_idx] - cache["hsc_aucst"][
                hsc_idx, test_idx
            ]
            projected = _project_epsg3035(cache["centers_latlon"][test_idx])
            for block_size in BLOCK_SIZES_M:
                scales[str(block_size)] = _paired_spatial_block_bootstrap(
                    delta,
                    _fixed_grid_blocks(projected, block_size),
                )

    result = {
        "step": "ap_LTT_spatial_utility",
        "region": source["region"],
        "model_seed": str(provenance["model_seed"]),
        "population_mode": "source_supported",
        "selection_risk_bound": "finite_population_serfling_remaining",
        "n_test": int(source["n_test_evaluated"]),
        "root_fallback": fallback,
        "protocol": {
            "coordinate_order": "latitude_longitude",
            "projection": "EPSG:3035",
            "grid_origin_m": [0, 0],
            "block_sizes_m": list(BLOCK_SIZES_M),
            "bootstrap_unit": "nonempty_spatial_block_with_all_paired_parcels",
            "bootstrap_replicates": N_BOOTSTRAP,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "minimum_blocks_for_ci": MIN_BLOCKS_FOR_CI,
            "estimand": "parcel_weighted_policy_minus_hsc_aucst_on_deployment_remainder",
        },
        "provenance": {
            "source_result_hash": _file_sha256(source_path, 16),
            "candidate_cache_hash": cache_hash,
            "checkpoint_hash": provenance["checkpoint_hash"],
            "split_file_hash": provenance["split_file_hash"],
            "split_seed": provenance["split_seed"],
            "test_parcel_ids_hash": provenance["test_parcel_ids_hash"],
            "n_test_parcel_ids": len(test_idx),
            "first_test_parcel_id_for_order_audit": parcel_ids[int(test_idx[0])],
        },
        "scales": scales,
    }
    output_path = _safe_output_path(cache_path.parent, output_name)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path


def _audit_and_rows(paths: list[Path]) -> list[dict[str, Any]]:
    expected_regions = ("LV007", "LV003", "LV005", "LV008", "LV009", "EE001", "EE004", "EE008", "EE009")
    expected = {(region, seed) for region in expected_regions for seed in (0, 1, 2)}
    found: dict[tuple[str, int], dict[str, Any]] = {}
    for path in paths:
        result = _load_json(path)
        key = (str(result["region"]), int(result["model_seed"]))
        if key in found:
            raise ValueError(f"duplicate spatial result: {key}")
        found[key] = result
    if set(found) != expected:
        raise ValueError(f"spatial result matrix mismatch: missing={sorted(expected - set(found))}")

    rows: list[dict[str, Any]] = []
    for region, seed in sorted(expected):
        result = found[(region, seed)]
        if result["root_fallback"]:
            for block_size in BLOCK_SIZES_M:
                rows.append(
                    {
                        "region": region,
                        "model_seed": seed,
                        "block_size_m": block_size,
                        "root_fallback": True,
                    }
                )
            continue
        for block_size in BLOCK_SIZES_M:
            scale = result["scales"][str(block_size)]
            rows.append(
                {
                    "region": region,
                    "model_seed": seed,
                    "block_size_m": block_size,
                    "root_fallback": False,
                    **scale,
                }
            )
    for region in expected_regions:
        for block_size in BLOCK_SIZES_M:
            counts = {
                row.get("n_blocks")
                for row in rows
                if row["region"] == region
                and row["block_size_m"] == block_size
                and not row["root_fallback"]
            }
            if len(counts) > 1:
                raise ValueError(f"{region} {block_size}m block counts differ across seeds")
    return rows


def _write_summary(rows: list[dict[str, Any]], json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "projection": "EPSG:3035",
            "block_sizes_m": list(BLOCK_SIZES_M),
            "bootstrap_replicates": N_BOOTSTRAP,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "minimum_blocks_for_ci": MIN_BLOCKS_FOR_CI,
        },
        "n_cells": 27,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fields = sorted({field for row in rows for field in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--cache-name", default=DEFAULT_CACHE_NAME)
    parser.add_argument("--source-name", default=DEFAULT_SOURCE_NAME)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cache_paths = sorted(args.runs_root.rglob(args.cache_name))
    if len(cache_paths) != 27:
        raise ValueError(f"expected 27 candidate caches, found {len(cache_paths)}")
    output_paths: list[Path] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                analyze_cache,
                path,
                source_name=args.source_name,
                output_name=args.output_name,
            ): path
            for path in cache_paths
        }
        for future in as_completed(futures):
            output_path = future.result()
            output_paths.append(output_path)
            print(f"SPATIAL_DONE {output_path.parent.name}", flush=True)

    rows = _audit_and_rows(output_paths)
    _write_summary(rows, args.output_json, args.output_csv)
    print("SPATIAL_CACHE_AUDIT_PASS results=27 scales=3", flush=True)


if __name__ == "__main__":
    main()
