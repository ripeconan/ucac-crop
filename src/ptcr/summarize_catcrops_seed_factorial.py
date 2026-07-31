"""Audit the minimal CatCrops backbone-seed × policy-seed diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

RESULT_NAME = "ap_ltt_catcrops_split0.json"
RUN_SPECS = (
    (0, 0, "cat_a2_current_year_exclude_same_id_seed0_20260728"),
    (0, 7, "cat_seed_factorial_b0_p7_20260728"),
    (0, 42, "cat_seed_factorial_b0_p42_20260728"),
    (7, 0, "cat_seed_factorial_b7_p0_20260728"),
    (42, 0, "cat_seed_factorial_b42_p0_20260728"),
)


def _axis_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {"n": len(rows)}
    for field in ("offline_policy_aucst", "offline_delta", "prefix_policy_aucst", "prefix_delta"):
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        payload[field] = {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    payload["offline_nonfallback"] = sum(
        row["offline_policy_selected"] != "ROOT_fallback" for row in rows
    )
    payload["prefix_nonfallback"] = sum(
        row["prefix_policy_selected"] != "ROOT_fallback" for row in rows
    )
    return payload


def summarize(records: list[tuple[int, int, dict[str, Any]]]) -> dict[str, Any]:
    if {(base, policy) for base, policy, _ in records} != {
        (0, 0),
        (0, 7),
        (0, 42),
        (7, 0),
        (42, 0),
    }:
        raise ValueError("factorial diagnostic must contain exactly the five frozen cells")
    for field in ("cal_parcel_ids_hash", "test_parcel_ids_hash", "split_file_hash"):
        values = {result["provenance"][field] for _, _, result in records}
        if len(values) != 1:
            raise ValueError(f"factorial cells differ in {field}")
    if len({result["provenance"]["checkpoint_hash"] for _, _, result in records}) != 5:
        raise ValueError("policy checkpoint hashes must be unique")

    rows: list[dict[str, Any]] = []
    for baseline_seed, policy_seed, result in sorted(records):
        if int(result["model_seed"]) != policy_seed:
            raise ValueError(
                f"result model_seed={result['model_seed']} does not match policy seed={policy_seed}"
            )
        offline = result["offline_mean_risk_ltt"]
        prefix = result["prefix_uniform_ltt"]
        rows.append(
            {
                "baseline_seed": baseline_seed,
                "policy_seed": policy_seed,
                "n_cal": result["n_cal"],
                "n_test": result["n_test"],
                "baseline_checkpoint_hash": result["provenance"]["baseline_checkpoint_hash"],
                "policy_checkpoint_hash": result["provenance"]["checkpoint_hash"],
                "offline_policy_selected": offline["policy"]["selected"],
                "offline_policy_aucst": offline["policy"]["test_aucst"],
                "offline_dense_aucst": offline["dense_hsc"]["test_aucst"],
                "offline_delta": offline["policy_minus_dense_hsc"]["mean"],
                "offline_ci_low": offline["policy_minus_dense_hsc"]["ci95"][0],
                "offline_ci_high": offline["policy_minus_dense_hsc"]["ci95"][1],
                "prefix_policy_selected": prefix["policy"]["selected"],
                "prefix_policy_aucst": prefix["policy"]["test_aucst"],
                "prefix_dense_aucst": prefix["dense_hsc"]["test_aucst"],
                "prefix_delta": prefix["policy_minus_dense_hsc"]["mean"],
                "prefix_ci_low": prefix["policy_minus_dense_hsc"]["ci95"][0],
                "prefix_ci_high": prefix["policy_minus_dense_hsc"]["ci95"][1],
            }
        )

    fixed_backbone = [row for row in rows if row["baseline_seed"] == 0]
    fixed_policy = [row for row in rows if row["policy_seed"] == 0]
    if len({row["baseline_checkpoint_hash"] for row in fixed_backbone}) != 1:
        raise ValueError("fixed-backbone axis does not share one baseline checkpoint")
    if len({row["baseline_checkpoint_hash"] for row in fixed_policy}) != 3:
        raise ValueError("fixed-policy axis does not contain three baseline checkpoints")

    return {
        "audit_status": "PASS",
        "dataset": "CatCrops_2022_to_2023",
        "design": "minimal_cross_baseline_seed_x_policy_seed",
        "n_results": 5,
        "rows": rows,
        "axes": {
            "fixed_backbone_seed0_vary_policy_seed": _axis_summary(fixed_backbone),
            "fixed_policy_seed0_vary_backbone_seed": _axis_summary(fixed_policy),
        },
        "interpretation_rule": (
            "Compare axis variability and ROOT fallback patterns; this five-cell diagnostic is "
            "descriptive and does not estimate a backbone×policy interaction."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for baseline_seed, policy_seed, run_name in RUN_SPECS:
        path = args.runs_root / run_name / RESULT_NAME
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(
            (baseline_seed, policy_seed, json.loads(path.read_text(encoding="utf-8")))
        )
    payload = summarize(records)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload["rows"][0]))
        writer.writeheader()
        writer.writerows(payload["rows"])
    print(json.dumps(payload["axes"], indent=2))


if __name__ == "__main__":
    main()
