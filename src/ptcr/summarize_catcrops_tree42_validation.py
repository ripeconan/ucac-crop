"""Audit the prospective CatCrops tree-42 validation over new backbones."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from ptcr.summarize_catcrops_source_tree_selection import best_feasible

BACKBONES = (1, 2, 3, 4, 5)
TREES = (0, 7, 42)
RESULT_NAME = "ap_ltt_catcrops_split0.json"


def run_name(backbone: int, tree: int) -> str:
    return f"cat_tree42_validation_b{backbone}_t{tree}_p0_20260728"


def summarize(cells: dict[tuple[int, int], dict[str, Any]]) -> dict[str, Any]:
    expected = {(backbone, tree) for backbone in BACKBONES for tree in TREES}
    if set(cells) != expected:
        raise ValueError("validation audit requires all 15 backbone/tree cells")
    results = {key: value["target"] for key, value in cells.items()}
    for field in ("cal_parcel_ids_hash", "test_parcel_ids_hash", "split_file_hash"):
        if len({result["provenance"][field] for result in results.values()}) != 1:
            raise ValueError(f"validation cells differ in {field}")
    if {result["provenance"]["model_seed"] for result in results.values()} != {0}:
        raise ValueError("validation must fix policy model seed 0")
    for backbone in BACKBONES:
        hashes = {
            results[(backbone, tree)]["provenance"]["baseline_checkpoint_hash"] for tree in TREES
        }
        if len(hashes) != 1:
            raise ValueError(f"backbone seed {backbone} does not share one checkpoint")
    for tree in TREES:
        fingerprints = {
            json.dumps(results[(backbone, tree)]["provenance"]["tree"], sort_keys=True)
            for backbone in BACKBONES
        }
        if len(fingerprints) != 1:
            raise ValueError(f"tree seed {tree} does not share one hierarchy")

    rows = []
    for backbone, tree in sorted(cells):
        source = best_feasible(cells[(backbone, tree)]["epochs"])
        target = results[(backbone, tree)]
        offline = target["offline_mean_risk_ltt"]
        prefix = target["prefix_uniform_ltt"]
        rows.append(
            {
                "backbone_seed": backbone,
                "tree_seed": tree,
                "source_aucst": source["aucst"],
                "source_risk": source["risk"],
                "offline_selected": offline["policy"]["selected"],
                "offline_delta": offline["policy_minus_dense_hsc"]["mean"],
                "offline_ci_low": offline["policy_minus_dense_hsc"]["ci95"][0],
                "prefix_selected": prefix["policy"]["selected"],
                "prefix_delta": prefix["policy_minus_dense_hsc"]["mean"],
                "prefix_ci_low": prefix["policy_minus_dense_hsc"]["ci95"][0],
            }
        )

    by_tree = {}
    for tree in TREES:
        tree_rows = [row for row in rows if row["tree_seed"] == tree]
        by_tree[str(tree)] = {
            "source_min_aucst": min(row["source_aucst"] for row in tree_rows),
            "source_mean_aucst": sum(row["source_aucst"] for row in tree_rows) / len(tree_rows),
            "offline_nonfallback": sum(
                row["offline_selected"] != "ROOT_fallback" for row in tree_rows
            ),
            "prefix_nonfallback": sum(
                row["prefix_selected"] != "ROOT_fallback" for row in tree_rows
            ),
            "offline_positive_ci": sum(row["offline_ci_low"] > 0 for row in tree_rows),
            "prefix_positive_ci": sum(row["prefix_ci_low"] > 0 for row in tree_rows),
            "offline_mean_delta": sum(row["offline_delta"] for row in tree_rows) / len(tree_rows),
            "prefix_mean_delta": sum(row["prefix_delta"] for row in tree_rows) / len(tree_rows),
        }
    primary = by_tree["42"]
    success = primary["offline_positive_ci"] >= 4 and primary["prefix_positive_ci"] >= 4
    return {
        "audit_status": "PASS",
        "step": "catcrops_tree42_prospective_backbone_seed_validation",
        "scope": "prospective new backbone seeds; reused development target",
        "manifest": "catcrops_tree42_backbone_validation_manifest_2026-07-28.json",
        "rows": rows,
        "by_tree_seed": by_tree,
        "primary": {
            "tree_seed": 42,
            "success_rule": "positive CI under offline and prefix in at least 4/5 seeds",
            "success": success,
        },
        "secondary_source_maximin_tree_seed": max(
            TREES, key=lambda tree: by_tree[str(tree)]["source_min_aucst"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    cells = {}
    for backbone in BACKBONES:
        for tree in TREES:
            root = args.runs_root / run_name(backbone, tree)
            cells[(backbone, tree)] = {
                "epochs": [
                    json.loads(line)
                    for line in (root / "epochs.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ],
                "target": json.loads((root / RESULT_NAME).read_text(encoding="utf-8")),
            }
    result = summarize(cells)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(json.dumps(result["primary"]), flush=True)


if __name__ == "__main__":
    main()
