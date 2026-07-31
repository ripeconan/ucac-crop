#!/usr/bin/env python3
"""Summarize the three-seed and ensemble Quinton 2020 robustness endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED_MEMBERS = ("seed0", "seed7", "seed42")
ALL_MEMBERS = (*SEED_MEMBERS, "ensemble")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite summary: {args.output}")
    results = {
        member: json.loads(
            (args.result_root / f"{member}.json").read_text(encoding="utf-8")
        )
        for member in ALL_MEMBERS
    }
    authorization_hashes = {
        result["provenance"]["authorization_sha256"] for result in results.values()
    }
    tree_hashes = {result["provenance"]["tree_sha256"] for result in results.values()}
    if len(authorization_hashes) != 1 or len(tree_hashes) != 1:
        raise ValueError("member evaluations do not share one authorization and tree")
    rows = {}
    for member, result in results.items():
        branch = result["results"]["branch_local"]
        rows[member] = {
            "aucst_delta": branch["deltas"]["aucst_delta"],
            "mean_wrong_delta": branch["deltas"]["mean_wrong_delta"],
            "early_aucst_delta": branch["deltas"]["early_aucst_delta"],
            "early_wrong_delta": branch["deltas"]["early_wrong_delta"],
            "stable_aucst_delta": branch["deltas"]["stable_aucst_delta"],
            "aucst_paired_field_ci": branch["paired_field_bootstrap"]["aucst"],
            "gates": result["stability_gates"],
        }
    strong = {
        "positive_aucst_3_of_3": all(rows[m]["aucst_delta"] > 0 for m in SEED_MEMBERS),
        "wrong_at_most_0_002_3_of_3": all(
            rows[m]["mean_wrong_delta"] <= 0.002 for m in SEED_MEMBERS
        ),
        "stable_at_least_minus_0_005_3_of_3": all(
            rows[m]["stable_aucst_delta"] >= -0.005 for m in SEED_MEMBERS
        ),
    }
    payload = {
        "schema_version": 1,
        "experiment": "Quinton three-seed spatiotemporal robustness summary",
        "members": rows,
        "strong_stability_gates": strong,
        "strong_stability_verdict": (
            "STRONG_STABILITY_PASS" if all(strong.values()) else "STRONG_STABILITY_FAIL"
        ),
        "ensemble_passes_member_stability": results["ensemble"][
            "passes_member_stability"
        ],
        "claim_boundary": (
            "later-year plus identity-heldout robustness on one public dataset; "
            "not a clean untouched N3 confirmation"
        ),
        "authorization_sha256": next(iter(authorization_hashes)),
        "tree_sha256": next(iter(tree_hashes)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
