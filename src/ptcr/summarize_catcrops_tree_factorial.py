"""Audit the full CatCrops backbone-seed x tree-seed factorial."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

RUNS = {
    (0, 0): "cat_a2_current_year_exclude_same_id_seed0_20260728",
    (0, 7): "cat_tree_factorial_b0_t7_p0_20260728",
    (0, 42): "cat_tree_swap_b0_t42_p0_20260728",
    (7, 0): "cat_tree_factorial_b7_t0_p0_20260728",
    (7, 7): "cat_seed_factorial_b7_p0_20260728",
    (7, 42): "cat_tree_factorial_b7_t42_p0_20260728",
    (42, 0): "cat_tree_swap_b42_t0_p0_20260728",
    (42, 7): "cat_tree_factorial_b42_t7_p0_20260728",
    (42, 42): "cat_seed_factorial_b42_p0_20260728",
}
RESULT_NAME = "ap_ltt_catcrops_split0.json"
SEEDS = (0, 7, 42)


def summarize(results: dict[tuple[int, int], dict[str, Any]]) -> dict[str, Any]:
    if set(results) != set(RUNS):
        raise ValueError("tree factorial requires all nine backbone/tree cells")
    for field in ("cal_parcel_ids_hash", "test_parcel_ids_hash", "split_file_hash"):
        values = {result["provenance"][field] for result in results.values()}
        if len(values) != 1:
            raise ValueError(f"factorial cells differ in {field}")
    if len({result["provenance"]["checkpoint_hash"] for result in results.values()}) != 9:
        raise ValueError("factorial policy checkpoint hashes must be unique")
    model_seeds = {result["provenance"]["model_seed"] for result in results.values()}
    if model_seeds != {0}:
        raise ValueError(f"factorial must fix policy model_seed=0, got {sorted(model_seeds)}")
    for backbone in SEEDS:
        hashes = {
            results[(backbone, tree)]["provenance"]["baseline_checkpoint_hash"] for tree in SEEDS
        }
        if len(hashes) != 1:
            raise ValueError(f"backbone seed {backbone} does not share one checkpoint")
    for tree in SEEDS:
        fingerprints = {
            json.dumps(results[(backbone, tree)]["provenance"]["tree"], sort_keys=True)
            for backbone in SEEDS
        }
        if len(fingerprints) != 1:
            raise ValueError(f"tree seed {tree} does not share one hierarchy")

    rows = []
    for backbone, tree in sorted(results):
        result = results[(backbone, tree)]
        offline = result["offline_mean_risk_ltt"]
        prefix = result["prefix_uniform_ltt"]
        rows.append(
            {
                "backbone_seed": backbone,
                "tree_seed": tree,
                "offline_selected": offline["policy"]["selected"],
                "offline_certified": offline["policy"]["cal_certified_count"],
                "offline_policy_aucst": offline["policy"]["test_aucst"],
                "offline_dense_aucst": offline["dense_hsc"]["test_aucst"],
                "offline_delta": offline["policy_minus_dense_hsc"]["mean"],
                "offline_ci_low": offline["policy_minus_dense_hsc"]["ci95"][0],
                "offline_ci_high": offline["policy_minus_dense_hsc"]["ci95"][1],
                "prefix_selected": prefix["policy"]["selected"],
                "prefix_certified": prefix["policy"]["all_prefix_certified_candidates"],
                "prefix_policy_aucst": prefix["policy"]["test_aucst"],
                "prefix_dense_aucst": prefix["dense_hsc"]["test_aucst"],
                "prefix_delta": prefix["policy_minus_dense_hsc"]["mean"],
                "prefix_ci_low": prefix["policy_minus_dense_hsc"]["ci95"][0],
                "prefix_ci_high": prefix["policy_minus_dense_hsc"]["ci95"][1],
            }
        )

    def axis_counts(axis: str, value: int) -> dict[str, int]:
        subset = [row for row in rows if row[axis] == value]
        return {
            "n": len(subset),
            "offline_nonfallback": sum(
                row["offline_selected"] != "ROOT_fallback" for row in subset
            ),
            "prefix_nonfallback": sum(row["prefix_selected"] != "ROOT_fallback" for row in subset),
            "offline_positive_ci": sum(row["offline_ci_low"] > 0 for row in subset),
            "prefix_positive_ci": sum(row["prefix_ci_low"] > 0 for row in subset),
        }

    return {
        "audit_status": "PASS",
        "step": "catcrops_backbone_seed_x_tree_seed_factorial",
        "dataset": "CatCrops_2022_to_2023",
        "design": "3x3_backbone_seed_x_source_confusion_tree_seed_policy_seed0",
        "rows": rows,
        "axes": {
            "by_backbone_seed": {str(seed): axis_counts("backbone_seed", seed) for seed in SEEDS},
            "by_tree_seed": {str(seed): axis_counts("tree_seed", seed) for seed in SEEDS},
        },
        "interpretation_rule": (
            "The nine cells describe backbone/tree compatibility under one fixed policy seed. "
            "They identify interaction patterns but do not estimate population-level seed "
            "variance or license target-informed pair selection."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    results = {
        key: json.loads((args.runs_root / run / RESULT_NAME).read_text(encoding="utf-8"))
        for key, run in RUNS.items()
    }
    result = summarize(results)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps({"status": "PASS", "output": str(args.output_json)}))


if __name__ == "__main__":
    main()
