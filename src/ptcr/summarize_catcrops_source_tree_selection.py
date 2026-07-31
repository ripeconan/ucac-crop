"""Test whether source validation can predict the robust CatCrops tree seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ptcr.summarize_catcrops_tree_factorial import RESULT_NAME, RUNS, SEEDS


def best_feasible(records: list[dict[str, Any]], risk_limit: float = 0.10) -> dict[str, Any]:
    candidates = [
        {
            "epoch": record["epoch"],
            "bias": candidate["bias"],
            "aucst": candidate["aucst"],
            "risk": candidate["mean_wrong"],
        }
        for record in records
        for candidate in record["val_hard"]
        if candidate["mean_wrong"] <= risk_limit
    ]
    if not candidates:
        return {"epoch": None, "bias": None, "aucst": -1.0, "risk": None}
    return max(candidates, key=lambda item: (item["aucst"], -item["risk"]))


def summarize(
    epoch_records: dict[tuple[int, int], list[dict[str, Any]]],
    target_results: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    if set(epoch_records) != set(RUNS) or set(target_results) != set(RUNS):
        raise ValueError("source selection audit requires all nine factorial cells")
    rows = []
    for backbone, tree in sorted(RUNS):
        source = best_feasible(epoch_records[(backbone, tree)])
        target = target_results[(backbone, tree)]
        offline = target["offline_mean_risk_ltt"]
        prefix = target["prefix_uniform_ltt"]
        rows.append(
            {
                "backbone_seed": backbone,
                "tree_seed": tree,
                "source_epoch": source["epoch"],
                "source_bias": source["bias"],
                "source_aucst": source["aucst"],
                "source_risk": source["risk"],
                "target_offline_nonfallback": offline["policy"]["selected"] != "ROOT_fallback",
                "target_prefix_nonfallback": prefix["policy"]["selected"] != "ROOT_fallback",
                "target_offline_ci_low": offline["policy_minus_dense_hsc"]["ci95"][0],
                "target_prefix_ci_low": prefix["policy_minus_dense_hsc"]["ci95"][0],
            }
        )

    by_tree = {}
    for tree in SEEDS:
        cells = [row for row in rows if row["tree_seed"] == tree]
        scores = [row["source_aucst"] for row in cells]
        by_tree[str(tree)] = {
            "source_min_aucst": min(scores),
            "source_mean_aucst": sum(scores) / len(scores),
            "target_offline_nonfallback": sum(row["target_offline_nonfallback"] for row in cells),
            "target_prefix_nonfallback": sum(row["target_prefix_nonfallback"] for row in cells),
            "target_offline_positive_ci": sum(row["target_offline_ci_low"] > 0 for row in cells),
            "target_prefix_positive_ci": sum(row["target_prefix_ci_low"] > 0 for row in cells),
        }

    selected_by_min = max(SEEDS, key=lambda seed: by_tree[str(seed)]["source_min_aucst"])
    selected_by_mean = max(SEEDS, key=lambda seed: by_tree[str(seed)]["source_mean_aucst"])
    target_robust = [
        seed
        for seed in SEEDS
        if by_tree[str(seed)]["target_offline_positive_ci"] == len(SEEDS)
        and by_tree[str(seed)]["target_prefix_positive_ci"] == len(SEEDS)
    ]
    return {
        "audit_status": "PASS",
        "step": "catcrops_source_only_tree_selection_audit",
        "dataset": "CatCrops_2022_to_2023",
        "design": "source validation only; fixed policy seed 0; target used only for retrospective audit",
        "rows": rows,
        "by_tree_seed": by_tree,
        "selection": {
            "source_maximin_tree_seed": selected_by_min,
            "source_mean_tree_seed": selected_by_mean,
            "retrospective_target_robust_tree_seeds": target_robust,
            "maximin_matches_target_robust": selected_by_min in target_robust,
            "mean_matches_target_robust": selected_by_mean in target_robust,
        },
        "interpretation_rule": (
            "A target-robust tree is not deployably selectable unless a predeclared source-only "
            "criterion identifies it. This retrospective audit may motivate, but cannot validate, "
            "a new selection rule on the already inspected 2023 target."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    epoch_records = {}
    target_results = {}
    for key, run in RUNS.items():
        root = args.runs_root / run
        epoch_records[key] = [
            json.loads(line)
            for line in (root / "epochs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        target_results[key] = json.loads((root / RESULT_NAME).read_text(encoding="utf-8"))
    result = summarize(epoch_records, target_results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["selection"]), flush=True)


if __name__ == "__main__":
    main()
