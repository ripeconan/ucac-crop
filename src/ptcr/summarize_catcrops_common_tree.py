"""Audit the three-backbone CatCrops common-tree diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

COMMON_RUNS = {
    0: "cat_common_tree_b0_p0_20260728",
    7: "cat_common_tree_b7_p0_20260728",
    42: "cat_common_tree_b42_p0_20260728",
}
ORIGINAL_RUNS = {
    0: "cat_a2_current_year_exclude_same_id_seed0_20260728",
    7: "cat_seed_factorial_b7_p0_20260728",
    42: "cat_seed_factorial_b42_p0_20260728",
}
RESULT_NAME = "ap_ltt_catcrops_split0.json"


def summarize(
    common: dict[int, dict[str, Any]], original: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    expected = {0, 7, 42}
    if set(common) != expected or set(original) != expected:
        raise ValueError("common-tree audit requires backbone seeds 0/7/42")
    tree_fingerprints = {
        json.dumps(result["provenance"]["tree"], sort_keys=True) for result in common.values()
    }
    if len(tree_fingerprints) != 1:
        raise ValueError("common-tree runs do not share one tree fingerprint")
    member_hashes = {
        tuple(result["provenance"]["tree_member_checkpoint_sha256"]) for result in common.values()
    }
    if len(member_hashes) != 1:
        raise ValueError("common-tree runs do not share tree-member checkpoints")
    if any(
        result["provenance"]["tree_aggregation"] != "arithmetic_mean_logits"
        for result in common.values()
    ):
        raise ValueError("common-tree runs do not declare mean-logit aggregation")
    for field in ("cal_parcel_ids_hash", "test_parcel_ids_hash", "split_file_hash"):
        values = {result["provenance"][field] for result in [*common.values(), *original.values()]}
        if len(values) != 1:
            raise ValueError(f"common/original runs differ in {field}")
    if len({result["provenance"]["baseline_checkpoint_hash"] for result in common.values()}) != 3:
        raise ValueError("common-tree runs do not contain three backbone checkpoints")

    rows = []
    for seed in sorted(expected):
        common_offline = common[seed]["offline_mean_risk_ltt"]["policy"]
        common_prefix = common[seed]["prefix_uniform_ltt"]["policy"]
        original_offline = original[seed]["offline_mean_risk_ltt"]["policy"]
        original_prefix = original[seed]["prefix_uniform_ltt"]["policy"]
        rows.append(
            {
                "backbone_seed": seed,
                "common_offline_selected": common_offline["selected"],
                "common_offline_certified": common_offline["cal_certified_count"],
                "common_offline_aucst": common_offline["test_aucst"],
                "common_offline_delta_vs_dense": common[seed]["offline_mean_risk_ltt"][
                    "policy_minus_dense_hsc"
                ]["mean"],
                "original_offline_selected": original_offline["selected"],
                "original_offline_aucst": original_offline["test_aucst"],
                "common_minus_original_offline_aucst": common_offline["test_aucst"]
                - original_offline["test_aucst"],
                "common_prefix_selected": common_prefix["selected"],
                "common_prefix_certified": common_prefix["all_prefix_certified_candidates"],
                "common_prefix_aucst": common_prefix["test_aucst"],
                "common_prefix_delta_vs_dense": common[seed]["prefix_uniform_ltt"][
                    "policy_minus_dense_hsc"
                ]["mean"],
                "original_prefix_selected": original_prefix["selected"],
                "original_prefix_aucst": original_prefix["test_aucst"],
                "common_minus_original_prefix_aucst": common_prefix["test_aucst"]
                - original_prefix["test_aucst"],
            }
        )
    return {
        "audit_status": "PASS",
        "step": "catcrops_common_tree_backbone_cross",
        "dataset": "CatCrops_2022_to_2023",
        "design": "fixed_mean_logit_source_tree_x_backbone_seed_with_policy_seed0",
        "tree": common[0]["provenance"]["tree"],
        "tree_member_checkpoint_sha256": list(next(iter(member_hashes))),
        "rows": rows,
        "interpretation_rule": (
            "If ROOT/non-ROOT differences persist under one identical tree, tree topology alone "
            "does not explain backbone-seed instability; remaining causes include posterior mass "
            "and backbone representation features consumed by the controller."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    common = {
        seed: json.loads((args.runs_root / run / RESULT_NAME).read_text(encoding="utf-8"))
        for seed, run in COMMON_RUNS.items()
    }
    original = {
        seed: json.loads((args.runs_root / run / RESULT_NAME).read_text(encoding="utf-8"))
        for seed, run in ORIGINAL_RUNS.items()
    }
    result = summarize(common, original)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps({"status": "PASS", "output": str(args.output_json)}))


if __name__ == "__main__":
    main()
