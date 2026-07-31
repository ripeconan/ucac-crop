"""Audit and summarize the three-seed CatCrops A2 target-calibrated LTT test."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

RESULT_NAME = "ap_ltt_catcrops_split0.json"


def summarize(paths: list[Path]) -> dict[str, Any]:
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    seeds = {int(result["model_seed"]) for result in results}
    if len(results) != 3 or seeds != {0, 7, 42}:
        raise ValueError(f"expected CatCrops seeds 0/7/42, found {sorted(seeds)}")
    for field in ("cal_parcel_ids_hash", "test_parcel_ids_hash", "split_file_hash"):
        values = {result["provenance"][field] for result in results}
        if len(values) != 1:
            raise ValueError(f"CatCrops seeds differ in {field}")

    rows: list[dict[str, Any]] = []
    for result in sorted(results, key=lambda value: value["model_seed"]):
        offline = result["offline_mean_risk_ltt"]
        prefix = result["prefix_uniform_ltt"]
        rows.append(
            {
                "model_seed": result["model_seed"],
                "n_cal": result["n_cal"],
                "n_test": result["n_test"],
                "offline_policy_selected": json.dumps(offline["policy"]["selected"]),
                "offline_policy_aucst": offline["policy"]["test_aucst"],
                "offline_policy_wrong": offline["policy"]["test_wrong"],
                "offline_dense_selected": json.dumps(offline["dense_hsc"]["selected"]),
                "offline_dense_aucst": offline["dense_hsc"]["test_aucst"],
                "offline_dense_wrong": offline["dense_hsc"]["test_wrong"],
                "offline_delta": offline["policy_minus_dense_hsc"]["mean"],
                "offline_ci_low": offline["policy_minus_dense_hsc"]["ci95"][0],
                "offline_ci_high": offline["policy_minus_dense_hsc"]["ci95"][1],
                "prefix_policy_selected": json.dumps(prefix["policy"]["selected"]),
                "prefix_policy_aucst": prefix["policy"]["test_aucst"],
                "prefix_dense_selected": json.dumps(prefix["dense_hsc"]["selected"]),
                "prefix_dense_aucst": prefix["dense_hsc"]["test_aucst"],
                "prefix_delta": prefix["policy_minus_dense_hsc"]["mean"],
                "prefix_ci_low": prefix["policy_minus_dense_hsc"]["ci95"][0],
                "prefix_ci_high": prefix["policy_minus_dense_hsc"]["ci95"][1],
            }
        )

    aggregates: dict[str, Any] = {}
    for field in (
        "offline_policy_aucst",
        "offline_dense_aucst",
        "offline_delta",
        "prefix_policy_aucst",
        "prefix_dense_aucst",
        "prefix_delta",
    ):
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        aggregates[field] = {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return {
        "audit_status": "PASS",
        "dataset": "CatCrops_2022_to_2023",
        "protocol": "current_year_exclude_same_id_target_calibrated_K5000",
        "n_results": 3,
        "offline_policy_ci_win_count": sum(row["offline_ci_low"] > 0 for row in rows),
        "prefix_policy_ci_win_count": sum(row["prefix_ci_low"] > 0 for row in rows),
        "rows": rows,
        "aggregates": aggregates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.runs_root.glob(f"cat_a2_*_20260728/{RESULT_NAME}"))
    payload = summarize(paths)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload["rows"][0]))
        writer.writeheader()
        writer.writerows(payload["rows"])
    print(json.dumps(payload["aggregates"], indent=2))


if __name__ == "__main__":
    main()
