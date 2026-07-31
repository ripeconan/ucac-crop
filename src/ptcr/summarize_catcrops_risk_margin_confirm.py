"""Summarize the frozen paired-seed two-year risk-margin confirmation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _load_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("provenance", {}).get("target_data_read") is not False:
        raise ValueError(f"result does not prove target_data_read=false: {path}")
    return result


def _metrics(result: dict[str, Any]) -> dict[str, float]:
    heldout = result["heldout_source_evaluation"]
    return {
        "aucst": float(heldout["hsc"]["aucst"]),
        "wrong": float(heldout["hsc"]["wrong"]),
        "final_information": float(heldout["hsc"]["final_information"]),
        "final_accuracy": float(heldout["leaf"]["final_accuracy"]),
        "wrong_branch_advantage": float(
            heldout["branch_margin"]["any_prefix_wrong_branch_advantage_rate"]
        ),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) < 2:
        raise ValueError("at least two paired seeds are required")
    metrics = tuple(rows[0]["delta"])
    summary = {}
    for metric in metrics:
        values = [float(row["delta"][metric]) for row in rows]
        summary[metric] = {
            "mean": statistics.fmean(values),
            "sample_sd": statistics.stdev(values),
            "min": min(values),
            "max": max(values),
        }
    criteria = {
        "mean_aucst_delta_ge_0p01": summary["aucst"]["mean"] >= 0.01,
        "mean_wrong_delta_le_0p002": summary["wrong"]["mean"] <= 0.002,
        "mean_final_information_delta_ge_neg0p005": (
            summary["final_information"]["mean"] >= -0.005
        ),
        "mean_wrong_branch_advantage_delta_le_neg0p01": (
            summary["wrong_branch_advantage"]["mean"] <= -0.01
        ),
    }
    return {
        "paired_delta_summary": summary,
        "frozen_criteria": criteria,
        "confirmatory_pass": all(criteria.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--tag", default="20260728c")
    parser.add_argument("--seeds", default="0,7,42")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite summary: {args.output}")
    seeds = [int(value) for value in args.seeds.split(",")]
    rows = []
    reference_hashes: set[str] = set()
    for seed in seeds:
        baseline_dir = args.runs_root / (
            f"cat_positive_context_transformer_current_year_static_s2_seed{seed}_"
            f"risk080_{args.tag}"
        )
        candidate_dir = args.runs_root / (
            f"cat_positive_context_transformer_two_year_static_s2_seed{seed}_"
            f"risk078_{args.tag}"
        )
        for run_dir in (baseline_dir, candidate_dir):
            if not (run_dir / "_SUCCESS").is_file():
                raise FileNotFoundError(f"incomplete paired run: {run_dir}")
        baseline = _load_result(baseline_dir / "development_result.json")
        candidate = _load_result(candidate_dir / "development_result.json")
        baseline_hash = baseline["provenance"]["heldout_source_indices_sha256"]
        candidate_hash = candidate["provenance"]["heldout_source_indices_sha256"]
        if baseline_hash != candidate_hash:
            raise ValueError(f"heldout parcel hashes differ for seed {seed}")
        reference_hashes.add(baseline_hash)
        baseline_metrics = _metrics(baseline)
        candidate_metrics = _metrics(candidate)
        rows.append(
            {
                "seed": seed,
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "delta": {
                    name: candidate_metrics[name] - baseline_metrics[name]
                    for name in baseline_metrics
                },
                "baseline_threshold": baseline["heldout_source_evaluation"]["hsc"][
                    "threshold"
                ],
                "candidate_threshold": candidate["heldout_source_evaluation"]["hsc"][
                    "threshold"
                ],
            }
        )
    if len(reference_hashes) != 1:
        raise ValueError("paired seeds did not use one heldout parcel set")
    result = {
        "method": "two_year_static_transformer_with_source_risk_margin",
        "claim_status": "source_only_frozen_paired_seed_confirmation",
        "seeds": seeds,
        "rows": rows,
        **summarize_rows(rows),
        "provenance": {
            "target_data_read": False,
            "heldout_source_indices_sha256": next(iter(reference_hashes)),
            "baseline_risk_limit": 0.080,
            "candidate_risk_limit": 0.078,
            "frozen_before_seed_results": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
