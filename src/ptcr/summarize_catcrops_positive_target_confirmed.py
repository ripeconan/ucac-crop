"""Summarize and bootstrap the frozen CatCrops 2023 retrospective stress test."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.paired_bootstrap_catcrops_positive import _bootstrap_delta

METRICS = (
    "aucst",
    "wrong",
    "final_information",
    "final_leaf_accuracy",
    "wrong_branch_advantage_rate",
)


def _aggregate_metrics(result: dict[str, Any]) -> dict[str, float]:
    target = result["target_evaluation"]
    return {
        "aucst": float(target["hsc"]["aucst"]),
        "wrong": float(target["hsc"]["wrong"]),
        "final_information": float(target["hsc"]["final_information"]),
        "final_leaf_accuracy": float(target["leaf"]["final_accuracy"]),
        "wrong_branch_advantage_rate": float(
            target["branch_margin"]["any_prefix_wrong_branch_advantage_rate"]
        ),
    }


def summarize_deltas(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) < 2:
        raise ValueError("at least two target seed pairs are required")
    summary = {}
    for metric in METRICS:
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
            summary["wrong_branch_advantage_rate"]["mean"] <= -0.01
        ),
    }
    strict_pass = all(criteria.values())
    core_directions_hold = (
        summary["aucst"]["mean"] > 0
        and summary["wrong_branch_advantage_rate"]["mean"] < 0
    )
    status = (
        "STRICT_TARGET_GO"
        if strict_pass
        else (
            "PARTIAL_CORE_DIRECTION_BUT_RISK_UTILITY_GATES_FAIL"
            if core_directions_hold
            else "TARGET_ROBUSTNESS_NO_GO_CORE_REVERSAL"
        )
    )
    return {
        "paired_delta_summary": summary,
        "frozen_target_criteria": criteria,
        "strict_target_pass": strict_pass,
        "core_directions_hold_on_mean": core_directions_hold,
        "target_status": status,
    }


def _load_cell(run_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not (run_dir / "_SUCCESS").is_file():
        raise FileNotFoundError(f"incomplete target evaluation: {run_dir}")
    result = json.loads((run_dir / "target_result.json").read_text(encoding="utf-8"))
    provenance = result.get("provenance", {})
    if provenance.get("target_data_read") is not True:
        raise ValueError(f"target result is not explicitly retrospective: {run_dir}")
    for field in (
        "target_used_for_training",
        "target_used_for_checkpoint_selection",
        "target_used_for_threshold_selection",
        "target_context_labels_used",
    ):
        if provenance.get(field) is not False:
            raise ValueError(f"unsafe target provenance field {field}: {run_dir}")
    with np.load(run_dir / "target_per_parcel_metrics.npz", allow_pickle=False) as arrays:
        copied = {name: np.asarray(arrays[name]) for name in arrays.files}
    return result, copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--tag", default="20260729t")
    parser.add_argument("--seeds", default="0,7,42")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260729)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite target summary: {args.output}")
    if args.replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")

    rows = []
    target_hashes: set[str] = set()
    seeds = [int(value) for value in args.seeds.split(",")]
    for seed in seeds:
        reference_dir = args.runs_root / (
            "cat_positive_target_context_transformer_current_year_static_s2_"
            f"seed{seed}_risk080_{args.tag}"
        )
        candidate_dir = args.runs_root / (
            "cat_positive_target_context_transformer_two_year_static_s2_"
            f"seed{seed}_risk078_{args.tag}"
        )
        reference_result, reference_arrays = _load_cell(reference_dir)
        candidate_result, candidate_arrays = _load_cell(candidate_dir)
        reference_hash = reference_result["provenance"]["target_indices_sha256"]
        candidate_hash = candidate_result["provenance"]["target_indices_sha256"]
        if reference_hash != candidate_hash:
            raise ValueError(f"target hashes differ for seed {seed}")
        target_hashes.add(reference_hash)
        for name in ("target_indices", "labels", "previous_class"):
            if not np.array_equal(reference_arrays[name], candidate_arrays[name]):
                raise ValueError(f"paired target array differs for seed {seed}: {name}")

        reference = {name: reference_arrays[name].astype(np.float64) for name in METRICS}
        candidate = {name: candidate_arrays[name].astype(np.float64) for name in METRICS}
        labels = reference_arrays["labels"].astype(np.int64)
        previous = reference_arrays["previous_class"].astype(np.int64)
        masks = {
            "all": np.ones(len(labels), dtype=bool),
            "previous_unknown": previous == 0,
            "previous_same_as_current": previous == labels + 1,
            "previous_differs_from_current": (previous > 0)
            & (previous != labels + 1),
        }
        strata = {}
        for offset, (name, mask) in enumerate(masks.items()):
            indices = np.flatnonzero(mask)
            strata[name] = {
                "samples": len(indices),
                "paired_bootstrap": _bootstrap_delta(
                    candidate,
                    reference,
                    indices,
                    replicates=args.replicates,
                    seed=args.bootstrap_seed + 10 * seed + offset,
                ),
            }
        reference_metrics = _aggregate_metrics(reference_result)
        candidate_metrics = _aggregate_metrics(candidate_result)
        rows.append(
            {
                "seed": seed,
                "reference": reference_metrics,
                "candidate": candidate_metrics,
                "delta": {
                    name: candidate_metrics[name] - reference_metrics[name]
                    for name in METRICS
                },
                "strata": strata,
            }
        )
    if len(target_hashes) != 1:
        raise ValueError("target seed pairs did not use one parcel set")

    result = {
        "analysis": "frozen CatCrops 2023 retrospective paired target stress test",
        "candidate": "two_year_static_risk078",
        "reference": "current_year_static_risk080",
        "seeds": seeds,
        "rows": rows,
        **summarize_deltas(rows),
        "provenance": {
            "target_data_read": True,
            "target_role": "retrospective_stress_test_only",
            "target_used_for_training_or_selection": False,
            "target_indices_sha256": next(iter(target_hashes)),
            "replicates": args.replicates,
            "frozen_gate_recorded_before_target_evaluation": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
