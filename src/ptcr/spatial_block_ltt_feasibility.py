"""Outcome-blind feasibility audit for unseen-spatial-block LTT.

Before choosing calibration/test blocks or reading candidate losses, count the
available EPSG:3035 grid blocks and ask whether a Hoeffding LTT certificate is
possible even in the best case of zero calibration loss.  This prevents a
costly, powerless block split from being mistaken for a method failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_occupancy_ltt import DELTA, RHO, _file_sha256
from ptcr.spatial_ltt_cache import BLOCK_SIZES_M, _fixed_grid_blocks, _project_epsg3035

DEFAULT_CACHE_NAME = "ap_ltt_candidate_metrics_split0.npz"
POLICY_CANDIDATES = 21
HSC_CANDIDATES = 19


def minimum_zero_loss_calibration_units(
    candidates: int, *, rho: float = RHO, delta: float = DELTA
) -> int:
    """Smallest K with exp(-2*K*rho^2) <= delta/candidates."""
    if candidates <= 0 or not 0 < rho < 1 or not 0 < delta < 1:
        raise ValueError("candidates must be positive and rho/delta must lie in (0,1)")
    return math.ceil(math.log(candidates / delta) / (2.0 * rho**2))


def audit_cache(cache_path: Path) -> dict[str, Any]:
    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        source_supported = cache["source_supported"].astype(bool)
        centers = cache["centers_latlon"][source_supported]
        projected = _project_epsg3035(centers)
        scales: dict[str, Any] = {}
        policy_min = minimum_zero_loss_calibration_units(POLICY_CANDIDATES)
        hsc_min = minimum_zero_loss_calibration_units(HSC_CANDIDATES)
        for block_size in BLOCK_SIZES_M:
            blocks = _fixed_grid_blocks(projected, block_size)
            n_blocks = len(np.unique(blocks, axis=0))
            max_cal = max(0, n_blocks - 1)
            scales[str(block_size)] = {
                "n_blocks_total": n_blocks,
                "max_cal_blocks_with_nonempty_test": max_cal,
                "policy_best_case_feasible": max_cal >= policy_min,
                "hsc_best_case_feasible": max_cal >= hsc_min,
            }
    return {
        "region": str(metadata["region"]),
        "model_seed": int(metadata["model_seed"]),
        "n_source_supported_parcels": int(source_supported.sum()),
        "cache_hash": _file_sha256(cache_path, 16),
        "scales": scales,
    }


def summarize(paths: list[Path]) -> dict[str, Any]:
    records = [audit_cache(path) for path in paths]
    keys = {(record["region"], record["model_seed"]) for record in records}
    if len(keys) != len(records):
        raise ValueError("duplicate region/seed cache")
    expected_seeds = {0, 1, 2}
    regions = sorted({record["region"] for record in records})
    for region in regions:
        seeds = {seed for found_region, seed in keys if found_region == region}
        if seeds != expected_seeds:
            raise ValueError(f"{region}: expected seeds {expected_seeds}, found {seeds}")
        for block_size in BLOCK_SIZES_M:
            counts = {
                record["scales"][str(block_size)]["n_blocks_total"]
                for record in records
                if record["region"] == region
            }
            if len(counts) != 1:
                raise ValueError(f"{region}: block counts differ across model seeds")

    policy_min = minimum_zero_loss_calibration_units(POLICY_CANDIDATES)
    hsc_min = minimum_zero_loss_calibration_units(HSC_CANDIDATES)
    primary = [
        record["scales"]["10000"]
        for record in records
    ]
    return {
        "step": "unseen_spatial_block_ltt_feasibility",
        "audit_status": "PASS",
        "outcome_blind": True,
        "protocol": {
            "population": "source_supported",
            "projection": "EPSG:3035",
            "fixed_grid_origin_m": [0, 0],
            "block_sizes_m": list(BLOCK_SIZES_M),
            "primary_block_size_m": 10_000,
            "risk_unit": "nonempty_spatial_block_mean_loss",
            "risk_bound": "iid_hoeffding_over_blocks",
            "rho": RHO,
            "delta": DELTA,
            "required_condition": "exp(-2*K*rho^2) <= delta/B at zero empirical loss",
            "test_requirement": "at least one geographically unseen block",
            "policy_candidates": POLICY_CANDIDATES,
            "hsc_candidates": HSC_CANDIDATES,
            "policy_min_cal_blocks_at_zero_loss": policy_min,
            "hsc_min_cal_blocks_at_zero_loss": hsc_min,
        },
        "n_records": len(records),
        "n_regions": len(regions),
        "primary_10km": {
            "policy_feasible_cells": sum(x["policy_best_case_feasible"] for x in primary),
            "hsc_feasible_cells": sum(x["hsc_best_case_feasible"] for x in primary),
            "total_cells": len(primary),
            "verdict": (
                "RUN_BLOCK_LTT"
                if any(x["policy_best_case_feasible"] or x["hsc_best_case_feasible"] for x in primary)
                else "STOP_POWERLESS_AT_10KM"
            ),
        },
        "records": records,
    }


def _write_csv(payload: dict[str, Any], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for record in payload["records"]:
        for block_size, scale in record["scales"].items():
            rows.append(
                {
                    "region": record["region"],
                    "model_seed": record["model_seed"],
                    "block_size_m": int(block_size),
                    **scale,
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--cache-name", default=DEFAULT_CACHE_NAME)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.runs_root.glob(f"*occupancy*/{args.cache_name}"))
    if not paths:
        raise FileNotFoundError(f"no caches named {args.cache_name} below {args.runs_root}")
    payload = summarize(paths)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_csv(payload, args.output_csv)
    print(json.dumps(payload["primary_10km"], indent=2))


if __name__ == "__main__":
    main()
