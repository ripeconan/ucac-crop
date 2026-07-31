"""Paired parcel bootstrap for source-heldout positive-method comparisons.

Checkpoint and HSC-threshold selection remain fixed.  The bootstrap resamples
the shared held-out source parcels, so it quantifies uncertainty in a method
difference without reusing the selection half or reading target-year data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.confusion_tree import load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.train_catcrops_baseline import MONTH_ENDS
from ptcr.train_catcrops_first_passage import (
    _softmax,
    _trajectory_for_threshold,
)
from ptcr.tseg import _desc_and_info, per_sample_aucst_hierarchical


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _per_parcel_metrics(
    run_dir: Path, hierarchy: Any, layout: TreeBranchLayout
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    result = json.loads((run_dir / "development_result.json").read_text(encoding="utf-8"))
    threshold = float(result["threshold_selection"]["selected_threshold"])
    arrays = np.load(run_dir / "source_prefix_logits.npz")
    logits = np.asarray(arrays["evaluation_logits"], dtype=np.float32)
    labels = np.asarray(arrays["evaluation_labels"], dtype=np.int64)
    posterior = _softmax(logits)
    trajectory = _trajectory_for_threshold(hierarchy, posterior, threshold)
    descendant, info = _desc_and_info(hierarchy)
    correct = descendant[trajectory, labels[:, None]]

    values = torch.from_numpy(posterior)
    targets = torch.from_numpy(labels)
    margins, active, _ = layout.cpu().branch_margins(values, targets)
    margin_mask = active[:, None].expand_as(margins)
    wrong_advantage = ((margins < 0) & margin_mask).any(dim=(1, 2)).numpy()
    metrics = {
        "aucst": per_sample_aucst_hierarchical(
            hierarchy, trajectory, labels, list(MONTH_ENDS)
        ),
        "wrong": (~correct).mean(axis=1, dtype=np.float64),
        "final_information": info[trajectory[:, -1]].astype(np.float64),
        "final_leaf_accuracy": (logits[:, -1].argmax(axis=-1) == labels).astype(
            np.float64
        ),
        "wrong_branch_advantage_rate": wrong_advantage.astype(np.float64),
    }
    return labels, metrics


def _bootstrap_delta(
    candidate: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    selected = np.asarray(indices, dtype=np.int64)
    if len(selected) < 2:
        raise ValueError("paired bootstrap stratum needs at least two parcels")
    rng = np.random.default_rng(seed)
    deltas = {
        name: np.asarray(candidate[name] - reference[name], dtype=np.float64)[selected]
        for name in candidate
    }
    samples = {name: np.empty(replicates, dtype=np.float64) for name in deltas}
    batch_size = min(128, replicates)
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        draw = rng.integers(0, len(selected), size=(stop - start, len(selected)))
        for name, values in deltas.items():
            samples[name][start:stop] = values[draw].mean(axis=1)
    output: dict[str, dict[str, float]] = {}
    for name, values in deltas.items():
        boot = samples[name]
        output[name] = {
            "delta": float(values.mean()),
            "ci95_low": float(np.quantile(boot, 0.025)),
            "ci95_high": float(np.quantile(boot, 0.975)),
            "probability_delta_gt_zero": float((boot > 0).mean()),
            "probability_delta_lt_zero": float((boot < 0).mean()),
        }
    return output


def compare(
    candidate_dir: Path,
    reference_dir: Path,
    context_root: Path,
    tree_artifact: Path,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    hierarchy, _ = load_tree_artifact(tree_artifact)
    layout = TreeBranchLayout(hierarchy)
    candidate_labels, candidate = _per_parcel_metrics(candidate_dir, hierarchy, layout)
    reference_labels, reference = _per_parcel_metrics(reference_dir, hierarchy, layout)
    if not np.array_equal(candidate_labels, reference_labels):
        raise ValueError("candidate and reference evaluation labels differ")
    candidate_partition = np.load(candidate_dir / "source_development_partition.npz")
    reference_partition = np.load(reference_dir / "source_development_partition.npz")
    evaluation_indices = np.asarray(
        candidate_partition["heldout_source_indices"], dtype=np.int64
    )
    if not np.array_equal(
        evaluation_indices, reference_partition["heldout_source_indices"]
    ):
        raise ValueError("candidate and reference held-out parcel indices differ")
    context = np.load(context_root / "context.npy", mmap_mode="r")[evaluation_indices]
    previous = np.asarray(context[:, 0], dtype=np.int64)
    masks = {
        "all": np.ones(len(candidate_labels), dtype=bool),
        "previous_unknown": previous == 0,
        "previous_same_as_current": previous == candidate_labels + 1,
        "previous_differs_from_current": (previous > 0)
        & (previous != candidate_labels + 1),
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
                replicates=replicates,
                seed=seed + offset,
            ),
        }
    return {
        "experiment": "CatCrops source-heldout paired parcel bootstrap",
        "estimand": "candidate minus reference with independently frozen thresholds",
        "candidate": str(candidate_dir),
        "reference": str(reference_dir),
        "replicates": replicates,
        "seed": seed,
        "strata": strata,
        "provenance": {
            "target_data_read": False,
            "candidate_result_sha256": _sha256(
                candidate_dir / "development_result.json"
            ),
            "reference_result_sha256": _sha256(
                reference_dir / "development_result.json"
            ),
            "tree_artifact_sha256": _sha256(tree_artifact),
            "context_manifest_sha256": _sha256(context_root / "manifest.json"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite bootstrap output: {args.output}")
    if args.replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    result = compare(
        args.candidate_dir,
        args.reference_dir,
        args.context_root,
        args.tree_artifact,
        replicates=args.replicates,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
