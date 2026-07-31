"""Audit the frozen 8-seed CatCrops target-budget adaptation experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

SEEDS = (0, 1, 2, 3, 4, 5, 7, 42)
VARIANTS = ("target_tree_only", "target_temperature_prior_tree")
PRIMARY = "target_temperature_prior_tree"
RESULT_NAME = "ap_ltt_target_adapt_split0.json"


def run_name(seed: int, variant: str) -> str:
    return f"cat_target_adapt_b{seed}_{variant}_p0_20260728"


def summarize(results: dict[tuple[int, str], dict[str, Any]]) -> dict[str, Any]:
    expected = {(seed, variant) for seed in SEEDS for variant in VARIANTS}
    if set(results) != expected:
        raise ValueError("target adaptation audit requires all 16 cells")
    for field in (
        "adapt_parcel_ids_hash",
        "cal_parcel_ids_hash",
        "test_parcel_ids_hash",
        "split_file_hash",
    ):
        if len({result["provenance"][field] for result in results.values()}) != 1:
            raise ValueError(f"adaptation cells differ in {field}")
    if {result["provenance"]["model_seed"] for result in results.values()} != {0}:
        raise ValueError("target adaptation must fix policy seed 0")
    for seed in SEEDS:
        hashes = {
            results[(seed, variant)]["provenance"]["baseline_checkpoint_hash"]
            for variant in VARIANTS
        }
        if len(hashes) != 1:
            raise ValueError(f"backbone seed {seed} does not share one checkpoint")
    if len(
        {results[(seed, PRIMARY)]["provenance"]["baseline_checkpoint_hash"] for seed in SEEDS}
    ) != len(SEEDS):
        raise ValueError("backbone checkpoints are not unique across seeds")

    rows = []
    for seed, variant in sorted(results):
        result = results[(seed, variant)]
        if result["protocol"]["adaptation"] != variant:
            raise ValueError("result adaptation name differs from its run")
        if (result["n_adapt"], result["n_cal"]) != (1500, 3500):
            raise ValueError("result does not use the frozen 1500/3500 allocation")
        offline = result["offline_mean_risk_ltt"]
        prefix = result["prefix_uniform_ltt"]
        rows.append(
            {
                "backbone_seed": seed,
                "variant": variant,
                "temperature": result["protocol"]["posterior_temperature"],
                "offline_selected": offline["policy"]["selected"],
                "offline_policy_aucst": offline["policy"]["test_aucst"],
                "offline_dense_aucst": offline["dense_hsc"]["test_aucst"],
                "offline_delta": offline["policy_minus_dense_hsc"]["mean"],
                "offline_ci_low": offline["policy_minus_dense_hsc"]["ci95"][0],
                "prefix_selected": prefix["policy"]["selected"],
                "prefix_policy_aucst": prefix["policy"]["test_aucst"],
                "prefix_dense_aucst": prefix["dense_hsc"]["test_aucst"],
                "prefix_delta": prefix["policy_minus_dense_hsc"]["mean"],
                "prefix_ci_low": prefix["policy_minus_dense_hsc"]["ci95"][0],
            }
        )

    by_variant = {}
    for variant in VARIANTS:
        variant_rows = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "n": len(variant_rows),
            "offline_nonfallback": sum(
                row["offline_selected"] != "ROOT_fallback" for row in variant_rows
            ),
            "prefix_nonfallback": sum(
                row["prefix_selected"] != "ROOT_fallback" for row in variant_rows
            ),
            "offline_positive_ci": sum(row["offline_ci_low"] > 0 for row in variant_rows),
            "prefix_positive_ci": sum(row["prefix_ci_low"] > 0 for row in variant_rows),
            "offline_mean_delta": sum(row["offline_delta"] for row in variant_rows)
            / len(variant_rows),
            "prefix_mean_delta": sum(row["prefix_delta"] for row in variant_rows)
            / len(variant_rows),
        }
    primary = by_variant[PRIMARY]
    seed_success = primary["offline_positive_ci"] >= 6 and primary["prefix_positive_ci"] >= 6
    aggregate_success = (
        primary["offline_mean_delta"] >= 0.01 and primary["prefix_mean_delta"] >= 0.01
    )
    return {
        "audit_status": "PASS",
        "step": "catcrops_target_budget_adaptation_8seed",
        "scope": "development validation; adaptation and certification are disjoint",
        "manifest": "catcrops_target_adaptation_manifest_2026-07-28.json",
        "rows": rows,
        "by_variant": by_variant,
        "primary": {
            "variant": PRIMARY,
            "seed_success": seed_success,
            "aggregate_success": aggregate_success,
            "success": seed_success and aggregate_success,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    results = {
        (seed, variant): json.loads(
            (args.runs_root / run_name(seed, variant) / RESULT_NAME).read_text(encoding="utf-8")
        )
        for seed in SEEDS
        for variant in VARIANTS
    }
    result = summarize(results)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps(result["primary"]), flush=True)


if __name__ == "__main__":
    main()
