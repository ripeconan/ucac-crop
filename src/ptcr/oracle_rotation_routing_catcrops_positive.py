"""Non-deployable source oracle for the rotation-routing headroom.

This is a mechanism upper bound, never a reported method: source ground-truth
labels decide whether each parcel uses the stable-prior expert or the
rotation-safe expert.  It tests whether perfect prior-validity detection would
materially improve the risk--utility frontier before spending compute on a
learned gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.confusion_tree import load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.train_catcrops_first_passage import (
    _leaf_metrics,
    _margin_metrics,
    _select_hsc_threshold,
    _softmax,
    _trajectory_metrics,
)


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    result = json.loads((run_dir / "development_result.json").read_text(encoding="utf-8"))
    logits = np.load(run_dir / "source_prefix_logits.npz")
    partition = np.load(run_dir / "source_development_partition.npz")
    return result, {name: logits[name] for name in logits.files}, {
        name: partition[name] for name in partition.files
    }


def oracle_compare(
    stable_dir: Path,
    rotation_dir: Path,
    context_root: Path,
    tree_artifact: Path,
    *,
    risk_limit: float,
) -> dict[str, Any]:
    stable_result, stable, stable_partition = _load(stable_dir)
    rotation_result, rotation, rotation_partition = _load(rotation_dir)
    for split in ("selection", "evaluation"):
        if not np.array_equal(
            stable[f"{split}_labels"], rotation[f"{split}_labels"]
        ):
            raise ValueError(f"{split} labels differ between experts")
    for key in ("selection_indices", "heldout_source_indices"):
        if not np.array_equal(stable_partition[key], rotation_partition[key]):
            raise ValueError(f"{key} differ between experts")

    context = np.load(context_root / "context.npy", mmap_mode="r")
    hierarchy, _ = load_tree_artifact(tree_artifact)
    layout = TreeBranchLayout(hierarchy)
    mixed: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for split, index_key in (
        ("selection", "selection_indices"),
        ("evaluation", "heldout_source_indices"),
    ):
        labels = stable[f"{split}_labels"]
        previous = np.asarray(context[stable_partition[index_key], 0], dtype=np.int64)
        prior_valid = previous == labels + 1
        masks[split] = prior_valid
        mixed[split] = np.where(
            prior_valid[:, None, None],
            stable[f"{split}_logits"],
            rotation[f"{split}_logits"],
        )

    selection_posterior = _softmax(mixed["selection"])
    evaluation_posterior = _softmax(mixed["evaluation"])
    threshold, frontier = _select_hsc_threshold(
        hierarchy,
        selection_posterior,
        stable["selection_labels"],
        risk_limit=risk_limit,
    )
    evaluation_labels = stable["evaluation_labels"]
    return {
        "experiment": "CatCrops source-only oracle rotation-routing upper bound",
        "claim_status": "non_deployable_oracle_not_a_method",
        "stable_expert": str(stable_dir),
        "rotation_or_unknown_expert": str(rotation_dir),
        "selection_prior_valid_fraction": float(masks["selection"].mean()),
        "evaluation_prior_valid_fraction": float(masks["evaluation"].mean()),
        "selected_threshold": threshold,
        "selection_frontier": frontier,
        "heldout_source_evaluation": {
            "hsc": _trajectory_metrics(
                hierarchy, evaluation_posterior, evaluation_labels, threshold
            ),
            "leaf": _leaf_metrics(mixed["evaluation"], evaluation_labels),
            "branch_margin": _margin_metrics(
                layout, evaluation_posterior, evaluation_labels
            ),
        },
        "expert_results": {
            "stable": stable_result["heldout_source_evaluation"],
            "rotation": rotation_result["heldout_source_evaluation"],
        },
        "provenance": {
            "target_data_read": False,
            "uses_source_ground_truth_for_oracle_routing": True,
            "heldout_source_used_only_for_upper_bound_evaluation": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable-dir", type=Path, required=True)
    parser.add_argument("--rotation-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--risk-limit", type=float, default=0.08)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite oracle output: {args.output}")
    result = oracle_compare(
        args.stable_dir,
        args.rotation_dir,
        args.context_root,
        args.tree_artifact,
        risk_limit=args.risk_limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
