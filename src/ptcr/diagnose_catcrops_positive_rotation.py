"""Source-heldout rotation-stratum diagnosis for positive-method runs."""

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
    _softmax,
    _trajectory_metrics,
)


def diagnose(
    run_dir: Path,
    context_root: Path,
    tree_artifact: Path,
) -> dict[str, Any]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    result = json.loads(
        (run_dir / "development_result.json").read_text(encoding="utf-8")
    )
    with np.load(run_dir / "source_development_partition.npz", allow_pickle=False) as split:
        evaluation_indices = np.asarray(split["heldout_source_indices"], dtype=np.int64)
    with np.load(run_dir / "source_prefix_logits.npz", allow_pickle=False) as arrays:
        logits = np.asarray(arrays["evaluation_logits"], dtype=np.float32)
        labels = np.asarray(arrays["evaluation_labels"], dtype=np.int64)
    if len(evaluation_indices) != len(labels):
        raise ValueError("heldout source rows and logits differ")
    context = np.load(context_root / "context.npy", mmap_mode="r")
    previous = np.asarray(context[evaluation_indices, 0], dtype=np.int64) - 1
    hierarchy, _ = load_tree_artifact(tree_artifact)
    layout = TreeBranchLayout(hierarchy)
    posterior = _softmax(logits)
    threshold = float(result["threshold_selection"]["selected_threshold"])

    masks = {
        "previous_unknown": previous < 0,
        "previous_same_as_current": (previous >= 0) & (previous == labels),
        "previous_differs_from_current": (previous >= 0) & (previous != labels),
    }
    strata: dict[str, Any] = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        strata[name] = {
            "samples": int(mask.sum()),
            "fraction": float(mask.mean()),
            "hsc": _trajectory_metrics(
                hierarchy, posterior[mask], labels[mask], threshold
            ),
            "leaf": _leaf_metrics(logits[mask], labels[mask]),
            "branch_margin": _margin_metrics(layout, posterior[mask], labels[mask]),
        }
    return {
        "experiment": "CatCrops positive-method rotation-stratum diagnosis",
        "run_dir": str(run_dir),
        "model": result["model"],
        "history": result["history"],
        "context": result["context"],
        "features": result["features"],
        "seed": result["seed"],
        "selected_hsc_threshold": threshold,
        "strata": strata,
        "provenance": {
            "target_data_read": False,
            "evaluation_indices_sha256": config["heldout_source_indices_sha256"],
            "checkpoint_sha256": result["provenance"]["checkpoint_sha256"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output-name", default="rotation_strata.json")
    args = parser.parse_args()
    output = args.run_dir / args.output_name
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing diagnosis: {output}")
    result = diagnose(args.run_dir, args.context_root, args.tree_artifact)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
