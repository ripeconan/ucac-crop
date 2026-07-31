"""Summarize the frozen source-only positive-method screen and GO gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _metrics(result: dict[str, Any]) -> dict[str, float]:
    heldout = result["heldout_source_evaluation"]
    return {
        "aucst": float(heldout["hsc"]["aucst"]),
        "wrong": float(heldout["hsc"]["wrong"]),
        "final_leaf_accuracy": float(heldout["leaf"]["final_accuracy"]),
        "wrong_branch_advantage_rate": float(
            heldout["branch_margin"]["any_prefix_wrong_branch_advantage_rate"]
        ),
        "mean_branch_margin": float(
            heldout["branch_margin"]["mean_true_minus_sibling_margin"]
        ),
    }


def _key(result: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        result["model"],
        result["history"],
        result["context"],
        result["features"],
    )


def _difference(candidate: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    return {name: candidate[name] - reference[name] for name in candidate}


def summarize(root: Path, tag: str, seed: int) -> dict[str, Any]:
    pattern = f"cat_positive_*_seed{seed}_{tag}/development_result.json"
    results = [json.loads(path.read_text(encoding="utf-8")) for path in root.glob(pattern)]
    if not results:
        raise FileNotFoundError(f"no completed results matching {pattern}")
    by_key = {_key(result): result for result in results}
    control_key = ("context_transformer", "current_year", "none", "s2")
    if control_key not in by_key:
        raise ValueError("paired screen is missing its frozen control")
    control_metrics = _metrics(by_key[control_key])

    rows: list[dict[str, Any]] = []
    for key in sorted(by_key):
        result = by_key[key]
        metrics = _metrics(result)
        delta = _difference(metrics, control_metrics)
        gate = {
            "aucst_gain_at_least_0.01": delta["aucst"] >= 0.01,
            "wrong_branch_advantage_reduction_at_least_0.01": (
                delta["wrong_branch_advantage_rate"] <= -0.01
            ),
            "final_leaf_accuracy_loss_at_most_0.005": (
                delta["final_leaf_accuracy"] >= -0.005
            ),
            "heldout_wrong_rate_not_materially_worse": delta["wrong"] <= 0.002,
        }
        matched_control_key = ("context_transformer", key[1], key[2], key[3])
        matched_control = by_key.get(matched_control_key)
        matched_delta = (
            _difference(metrics, _metrics(matched_control))
            if matched_control is not None
            else None
        )
        architecture_gate = None
        if key[0] != "context_transformer" and matched_delta is not None:
            architecture_gate = {
                "aucst_gain_at_least_0.01": matched_delta["aucst"] >= 0.01,
                "wrong_branch_advantage_reduction_at_least_0.01": (
                    matched_delta["wrong_branch_advantage_rate"] <= -0.01
                ),
                "final_leaf_accuracy_loss_at_most_0.005": (
                    matched_delta["final_leaf_accuracy"] >= -0.005
                ),
                "heldout_wrong_rate_not_materially_worse": matched_delta["wrong"] <= 0.002,
            }
        screen_go = all(gate.values())
        research_go = bool(
            screen_go
            and architecture_gate is not None
            and all(architecture_gate.values())
        )
        rows.append(
            {
                "model": key[0],
                "history": key[1],
                "context": key[2],
                "features": key[3],
                "seed": result["seed"],
                "best_epoch": result["best_epoch"],
                "parameter_count": result["parameter_count"],
                "metrics": metrics,
                "delta_vs_frozen_control": delta,
                "screen_gate_vs_plain_control": gate,
                "screen_go_vs_plain_control": screen_go,
                "matched_information_control": matched_control_key,
                "delta_vs_matched_information_control": matched_delta,
                "architecture_gate": architecture_gate,
                "research_go": research_go,
                "target_data_read": result["provenance"]["target_data_read"],
            }
        )

    paired_effects: list[dict[str, Any]] = []
    for key, result in sorted(by_key.items()):
        model, history, context, features = key
        comparisons = {
            "static_context_minus_none": (model, history, "none", features),
            "two_year_minus_current_year": (model, "current_year", context, features),
            "cloud_quality_minus_s2": (model, history, context, "s2"),
        }
        for contrast, reference_key in comparisons.items():
            applicable = (
                (contrast.startswith("static") and context == "static")
                or (contrast.startswith("two_year") and history == "two_year")
                or (contrast.startswith("cloud") and features == "s2_cp")
            )
            if applicable and reference_key in by_key:
                paired_effects.append(
                    {
                        "contrast": contrast,
                        "candidate": key,
                        "reference": reference_key,
                        "delta": _difference(
                            _metrics(result), _metrics(by_key[reference_key])
                        ),
                    }
                )

    return {
        "experiment": "CatCrops positive-method source-only directional screen",
        "tag": tag,
        "seed": seed,
        "control": {
            "key": control_key,
            "metrics": control_metrics,
        },
        "frozen_gate": {
            "aucst_delta_min": 0.01,
            "wrong_branch_advantage_rate_delta_max": -0.01,
            "final_leaf_accuracy_delta_min": -0.005,
            "heldout_wrong_rate_delta_max": 0.002,
        },
        "rows": rows,
        "paired_effects": paired_effects,
        "go_candidates": [
            [row["model"], row["history"], row["context"], row["features"]]
            for row in rows
            if row["research_go"]
        ],
        "all_target_data_unread": all(not row["target_data_read"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.tag, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
