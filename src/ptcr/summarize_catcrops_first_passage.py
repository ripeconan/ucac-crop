"""Compare one paired TFPR source-development pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def summarize_pair(control: dict[str, Any], tfpr: dict[str, Any]) -> dict[str, Any]:
    if control["variant"] != "multi_prefix_ce" or tfpr["variant"] not in {
        "tfpr",
        "tfpr_pareto",
    }:
        raise ValueError("expected one multi_prefix_ce control and one TFPR-family result")
    if int(control["seed"]) != int(tfpr["seed"]):
        raise ValueError("paired development runs must use the same model seed")
    for key in (
        "split_artifact_sha256",
        "tree_artifact_sha256",
        "selection_indices_sha256",
        "heldout_source_indices_sha256",
    ):
        if control["provenance"][key] != tfpr["provenance"][key]:
            raise ValueError(f"paired development provenance differs in {key}")
    if control["provenance"]["target_data_read"] or tfpr["provenance"]["target_data_read"]:
        raise ValueError("source-development pilot unexpectedly read target data")

    control_eval = control["heldout_source_evaluation"]
    tfpr_eval = tfpr["heldout_source_evaluation"]
    deltas = {
        "hsc_aucst": tfpr_eval["hsc"]["aucst"] - control_eval["hsc"]["aucst"],
        "hsc_wrong": tfpr_eval["hsc"]["wrong"] - control_eval["hsc"]["wrong"],
        "leaf_final_accuracy": (
            tfpr_eval["leaf"]["final_accuracy"]
            - control_eval["leaf"]["final_accuracy"]
        ),
        "mean_branch_margin": (
            tfpr_eval["branch_margin"]["mean_true_minus_sibling_margin"]
            - control_eval["branch_margin"]["mean_true_minus_sibling_margin"]
        ),
        "any_wrong_advantage_rate": (
            tfpr_eval["branch_margin"]["any_prefix_wrong_branch_advantage_rate"]
            - control_eval["branch_margin"]["any_prefix_wrong_branch_advantage_rate"]
        ),
    }
    checks = {
        "aucst_gain_at_least_0.01": deltas["hsc_aucst"] >= 0.01,
        "heldout_source_wrong_at_most_0.10": tfpr_eval["hsc"]["wrong"] <= 0.10,
        "leaf_accuracy_drop_at_most_0.005": deltas["leaf_final_accuracy"] >= -0.005,
        "wrong_advantage_rate_reduced_by_0.01": deltas["any_wrong_advantage_rate"] <= -0.01,
    }
    return {
        "step": "tfpr_paired_source_development_pilot",
        "seed": int(tfpr["seed"]),
        "variant": tfpr["variant"],
        "scope": "source-only directional mechanism gate; not a target-domain claim",
        "control": control_eval,
        "tfpr": tfpr_eval,
        "tfpr_minus_control": deltas,
        "directional_gate": {
            "checks": checks,
            "pass": all(checks.values()),
            "consequence": (
                "run the second paired source seed before any target evaluation"
                if all(checks.values())
                else "do not run target evaluation; diagnose or stop TFPR"
            ),
        },
        "provenance": {
            key: tfpr["provenance"][key]
            for key in (
                "split_artifact_sha256",
                "tree_artifact_sha256",
                "selection_indices_sha256",
                "heldout_source_indices_sha256",
                "target_data_read",
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--tfpr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    control = json.loads(args.control.read_text(encoding="utf-8"))
    tfpr = json.loads(args.tfpr.read_text(encoding="utf-8"))
    result = summarize_pair(control, tfpr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
