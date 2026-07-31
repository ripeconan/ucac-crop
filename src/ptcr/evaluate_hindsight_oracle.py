"""Evaluate label-aware legal-trajectory upper bounds for Stage 1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.evaluate_flat_hsc import _trajectory_metrics as _flat_trajectory_metrics
from ptcr.evaluate_hsc import _manifest_codes, _trajectory_metrics as _hcat_trajectory_metrics
from ptcr.hsc import EncodedTargets, HcatHierarchy


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cat_hindsight_trajectory(
    leaf_predictions: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Publish at the first correct leaf prediction and legally hold it."""

    values = np.asarray(leaf_predictions)
    targets = np.asarray(labels)
    if values.ndim != 2 or targets.shape != (len(values),):
        raise ValueError("Cat oracle inputs must have shapes [sample,time] and [sample]")
    result = np.zeros(values.shape, dtype=np.int32)
    held = np.zeros(len(values), dtype=np.int32)
    for time_index in range(values.shape[1]):
        acquire = (held == 0) & (values[:, time_index] == targets)
        held[acquire] = targets[acquire] + 1
        result[:, time_index] = held
    return result


def hcat_hindsight_trajectory(
    hierarchy: HcatHierarchy,
    leaf_predictions: np.ndarray,
    targets: EncodedTargets,
) -> np.ndarray:
    """Hold or descend to the deepest currently supported correct ancestor.

    This label-aware upper bound may only use nodes on the current predicted
    source-leaf path.  Once it publishes a correct node it can hold that node,
    or descend later along the same true branch; it can never revoke or jump.
    """

    values = np.asarray(leaf_predictions)
    if values.ndim != 2 or values.shape[0] != len(targets.deepest_supported):
        raise ValueError("HCAT oracle predictions must have shape [sample,time]")
    if (values < 0).any() or (values >= len(hierarchy.classes)).any():
        raise ValueError("HCAT oracle leaf prediction points outside source classes")
    depth = hierarchy.depths
    score = hierarchy.information_coverage + 1e-6 * depth
    result = np.zeros(values.shape, dtype=np.int32)
    held = np.zeros(len(values), dtype=np.int32)
    rows = np.arange(len(values))
    for time_index in range(values.shape[1]):
        supported = hierarchy.descendants[:, values[:, time_index]].T
        eligible = supported & targets.correct_nodes
        candidate_score = np.where(eligible, score[None, :], -1.0)
        candidate = candidate_score.argmax(axis=1).astype(np.int32)
        descend = depth[candidate] > depth[held]
        # Correct HCAT nodes for one target form a single path.  The depth
        # check therefore implements the legal descendant transition.
        held[descend] = candidate[descend]
        if not targets.correct_nodes[rows, held].all():
            raise RuntimeError("oracle trajectory left the target's correct branch")
        result[:, time_index] = held
    return result


def _save(path: Path, values: np.ndarray) -> dict[str, int | str]:
    np.save(path, values.astype(np.int16, copy=False))
    return {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--hierarchy", choices=["cat_root_leaf", "hcat"], required=True)
    args = parser.parse_args()

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")
    metadata = json.loads((args.logits_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(value) for value in metadata["cutoff_days"]]
    logits = np.load(args.logits_dir / "target_test_logits.npy", mmap_mode="r")
    labels = np.load(args.logits_dir / "target_test_labels.npy")
    if logits.shape[:2] != (len(labels), len(cutoffs)):
        raise ValueError("target logits do not match labels and cutoff metadata")
    leaf_predictions = np.asarray(logits.argmax(axis=2), dtype=np.int32)
    result: dict[str, Any] = {
        "baseline": "label-aware hindsight legal-trajectory oracle",
        "source_logits": str(args.logits_dir.resolve()),
        "hierarchy": args.hierarchy,
        "cutoff_days": cutoffs,
        "uses_target_labels": True,
        "eligible_for_method_comparison": False,
    }
    trajectories: dict[str, np.ndarray] = {}
    if args.hierarchy == "cat_root_leaf":
        trajectory = cat_hindsight_trajectory(leaf_predictions, labels)
        trajectories["target_all"] = trajectory
        result["target_all"] = _flat_trajectory_metrics(trajectory, labels, cutoffs)
        mask_path = args.logits_dir / "target_exclude_same_id_mask.npy"
        if mask_path.is_file():
            mask = np.load(mask_path)
            if mask.shape != labels.shape or mask.dtype != np.bool_:
                raise ValueError("invalid exclude-same-ID mask")
            trajectories["target_exclude_same_id"] = trajectory[mask]
            result["target_exclude_same_id"] = _flat_trajectory_metrics(
                trajectory[mask], labels[mask], cutoffs
            )
    else:
        classes = tuple(str(value) for value in metadata["classes"])
        hierarchy = HcatHierarchy.from_classes(classes)
        targets = hierarchy.encode_targets(
            _manifest_codes(args.logits_dir / "target_test_manifest.csv")
        )
        trajectory = hcat_hindsight_trajectory(hierarchy, leaf_predictions, targets)
        trajectories["target_test"] = trajectory
        result["target_test"] = _hcat_trajectory_metrics(
            hierarchy, trajectory, labels, cutoffs, targets
        )
        result["reachable_label_space_oracle"] = hierarchy.open_metrics(
            targets.deepest_supported, targets
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    records = {
        f"{name}_predictions.npy": _save(
            args.artifacts_dir / f"{name}_predictions.npy", values
        )
        for name, values in trajectories.items()
    }
    manifest = {
        "status": "PASS",
        "metrics_sha256": _sha256(args.output),
        "artifacts": records,
    }
    (args.artifacts_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
