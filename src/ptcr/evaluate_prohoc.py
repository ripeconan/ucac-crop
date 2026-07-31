"""Evaluate independently trained ProHOC multi-depth crop classifiers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_hsc import (
    _fit_inverse_temperature,
    _manifest_codes,
    _softmax,
    _trajectory_metrics,
)
from ptcr.hsc import EncodedTargets, HcatHierarchy
from ptcr.prohoc import fuse_complementary_probabilities


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_level_arrays(
    directory: Path, levels: list[dict[str, Any]], split: str
) -> list[np.ndarray]:
    arrays = []
    for level in levels:
        path = directory / str(level[f"{split}_logits"])
        arrays.append(np.load(path, mmap_mode="r"))
    return arrays


def _derive_depth_labels(
    validation_labels: np.ndarray, parent_maps: list[np.ndarray]
) -> list[np.ndarray]:
    labels = np.asarray(validation_labels)
    if labels.ndim != 1 or (labels < 0).any():
        raise ValueError("ProHOC depth calibration requires known validation leaf labels")
    depth_labels = [labels.astype(np.int64)]
    for mapping in parent_maps:
        if mapping.ndim != 1 or mapping.dtype.kind not in "iu":
            raise ValueError("ProHOC parent maps must be integer vectors")
        if (depth_labels[-1] >= len(mapping)).any():
            raise ValueError("validation label points outside a ProHOC depth map")
        depth_labels.append(mapping[depth_labels[-1]])
    return depth_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--multidepth-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--root-betas", type=float, nargs="+", default=[0.0, 0.25, 1.0])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.artifacts_dir is not None and args.artifacts_dir.exists() and any(
        args.artifacts_dir.iterdir()
    ):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")

    base_metadata = json.loads(
        (args.logits_dir / "metadata.json").read_text(encoding="utf-8")
    )
    depth_metadata = json.loads(
        (args.multidepth_dir / "metadata.json").read_text(encoding="utf-8")
    )
    classes = tuple(base_metadata["classes"])
    cutoffs = [int(value) for value in base_metadata["cutoff_days"]]
    hierarchy = HcatHierarchy.from_classes(classes)
    node_lookup = {name: index for index, name in enumerate(hierarchy.nodes)}
    levels = depth_metadata["levels"]
    level_node_indices = [
        np.asarray([node_lookup[name] for name in level["nodes"]], dtype=np.int32)
        for level in levels
    ]
    parent_maps = [np.asarray(values, dtype=np.int32) for values in depth_metadata["parent_maps"]]
    validation_logits = _load_level_arrays(args.multidepth_dir, levels, "validation")
    target_logits = _load_level_arrays(args.multidepth_dir, levels, "target_test")
    validation_labels = np.load(args.logits_dir / "validation_labels.npy")
    target_labels = np.load(args.logits_dir / "target_test_labels.npy")
    if not np.array_equal(level_node_indices[0], hierarchy.leaf_indices):
        raise ValueError("fine ProHOC level must follow the source leaf-class order")
    expected_shape = (len(validation_labels), len(cutoffs))
    for depth, values in enumerate(validation_logits):
        if values.shape[:2] != expected_shape or values.shape[2] != len(level_node_indices[depth]):
            raise ValueError(f"invalid validation logits shape at depth {depth}: {values.shape}")
    for depth, values in enumerate(target_logits):
        target_shape = (len(target_labels), len(cutoffs), len(level_node_indices[depth]))
        if values.shape != target_shape:
            raise ValueError(f"invalid target logits shape at depth {depth}: {values.shape}")

    depth_labels = _derive_depth_labels(validation_labels, parent_maps)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    calibrated_validation: list[np.ndarray] = []
    calibrated_target: list[np.ndarray] = []
    scales: list[list[float]] = []
    for depth, (valid_logits, test_logits) in enumerate(zip(validation_logits, target_logits)):
        valid = np.empty(valid_logits.shape, dtype=np.float32)
        test = np.empty(test_logits.shape, dtype=np.float32)
        depth_scales = []
        for time_index in range(len(cutoffs)):
            scale = _fit_inverse_temperature(
                valid_logits[:, time_index], depth_labels[depth], device
            )
            depth_scales.append(scale)
            valid[:, time_index] = _softmax(
                np.asarray(valid_logits[:, time_index], dtype=np.float32) * scale
            )
            test[:, time_index] = _softmax(
                np.asarray(test_logits[:, time_index], dtype=np.float32) * scale
            )
        calibrated_validation.append(valid)
        calibrated_target.append(test)
        scales.append(depth_scales)

    target_encoding: EncodedTargets | None = None
    if (target_labels < 0).any():
        target_encoding = hierarchy.encode_targets(
            _manifest_codes(args.logits_dir / "target_test_manifest.csv")
        )
    result: dict[str, Any] = {
        "baseline": "ProHOC compprob adaptation with independent multi-depth networks",
        "official_source_commit": "aec9cd47d36359b112af9ce2dee5661917224224",
        "source_run": base_metadata["source_run"],
        "cutoff_days": cutoffs,
        "inverse_temperatures_by_depth": scales,
        "root_betas": {},
    }
    artifact_records: dict[str, dict[str, int | str]] = {}
    if args.artifacts_dir is not None:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for beta in args.root_betas:
        beta_result: dict[str, Any] = {}
        for split, posteriors, labels, encoded in (
            ("validation", calibrated_validation, validation_labels, None),
            ("target_test", calibrated_target, target_labels, target_encoding),
        ):
            trajectory = []
            for time_index in range(len(cutoffs)):
                fused = fuse_complementary_probabilities(
                    [values[:, time_index] for values in posteriors],
                    parent_maps,
                    level_node_indices,
                    len(hierarchy.nodes),
                    root_beta=beta,
                )
                trajectory.append(fused.argmax(axis=1).astype(np.int32))
            predictions = np.stack(trajectory, axis=1)
            beta_result[split] = _trajectory_metrics(
                hierarchy, predictions, labels, cutoffs, encoded
            )
            if args.artifacts_dir is not None:
                tag = str(beta).replace("-", "m").replace(".", "p")
                path = args.artifacts_dir / f"root_beta_{tag}_{split}_predictions.npy"
                np.save(path, predictions.astype(np.int16, copy=False))
                artifact_records[path.name] = {
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
        result["root_betas"][str(beta)] = beta_result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.artifacts_dir is not None:
        manifest = {
            "status": "PASS",
            "base_logits": str(args.logits_dir.resolve()),
            "multidepth_logits": str(args.multidepth_dir.resolve()),
            "metrics_sha256": _sha256(args.output),
            "artifacts": artifact_records,
        }
        (args.artifacts_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
