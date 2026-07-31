"""Evaluate conservative root-plus-leaf HSC trajectories for CatCrops."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_hsc import _fit_inverse_temperature, _leaf_metrics, _softmax

RISK_TARGETS = (0.05, 0.10, 0.20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _flat_predictions(posterior: np.ndarray, threshold: float) -> np.ndarray:
    """Return root=0 or one-based leaf indices without inventing intermediate nodes."""
    confidence = posterior.max(axis=1)
    leaves = posterior.argmax(axis=1).astype(np.int32) + 1
    return np.where(confidence >= threshold, leaves, 0).astype(np.int32)


def _flat_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    if predictions.shape != labels.shape:
        raise ValueError("flat predictions and labels must have matching shapes")
    published = predictions > 0
    correct = ~published | ((predictions - 1) == labels)
    return {
        "ancestor_accuracy": float(correct.mean()),
        "wrong_branch_rate": float((~correct).mean()),
        "information_coverage": float(published.mean()),
        "correct_information": float((published & correct).mean()),
        "samples": len(labels),
    }


def _choose_threshold(
    posterior: np.ndarray, labels: np.ndarray, risk_target: float
) -> tuple[float, dict[str, float | int]]:
    best: tuple[float, dict[str, float | int]] | None = None
    for threshold in np.linspace(0.0, 1.0, 51):
        metrics = _flat_metrics(_flat_predictions(posterior, float(threshold)), labels)
        if float(metrics["wrong_branch_rate"]) <= risk_target + 1e-12 and (
            best is None
            or float(metrics["information_coverage"])
            > float(best[1]["information_coverage"])
        ):
            best = (float(threshold), metrics)
    if best is None:
        raise RuntimeError("root prediction must make every risk target feasible")
    return best


def _monotone_projection(predictions: np.ndarray) -> np.ndarray:
    """Once a flat leaf is published, hold that exact branch to the horizon."""
    values = np.asarray(predictions)
    if values.ndim != 2:
        raise ValueError("trajectory must have shape [samples, time]")
    projected = values.copy()
    locked = np.zeros(len(values), dtype=np.int32)
    for time_index in range(values.shape[1]):
        current = values[:, time_index]
        acquire = (locked == 0) & (current > 0)
        locked[acquire] = current[acquire]
        projected[:, time_index] = locked
    return projected


def _trajectory_metrics(
    predictions: np.ndarray, labels: np.ndarray, cutoffs: list[int]
) -> dict[str, Any]:
    values = np.asarray(predictions)
    if values.shape != (len(labels), len(cutoffs)):
        raise ValueError("trajectory shape does not match labels and cutoffs")
    published = values > 0
    correct = ~published | ((values - 1) == labels[:, None])
    correct_information = published & correct
    x = np.asarray([0, *cutoffs], dtype=np.float64)
    y = np.asarray([0.0, *correct_information.mean(axis=0)], dtype=np.float64)
    revisions = (values[:, 1:] != values[:, :-1]).sum(axis=1)
    earlier = values[:, :-1]
    later = values[:, 1:]
    contradictions = (earlier > 0) & (later != earlier)
    stable_correct = np.logical_and.accumulate(correct_information[:, ::-1], axis=1)[:, ::-1]
    reached = stable_correct.any(axis=1)
    first = stable_correct.argmax(axis=1)
    reached_days = np.asarray(cutoffs)[first[reached]]
    return {
        "per_cutoff": {
            str(cutoff): _flat_metrics(values[:, index], labels)
            for index, cutoff in enumerate(cutoffs)
        },
        "auc_correct_information_time": float(np.trapezoid(y, x) / x[-1]),
        "mean_revisions": float(revisions.mean()),
        "unchanged_fraction": float((revisions == 0).mean()),
        "branch_contradictions": int(contradictions.sum()),
        "branch_contradiction_fraction": float(
            contradictions.mean() if contradictions.size else 0.0
        ),
        "time_to_stable_correct_leaf": {
            "reached_fraction": float(reached.mean()),
            "median_cutoff_day": float(np.median(reached_days)) if len(reached_days) else None,
        },
    }


def _save_trajectory(
    root: Path, name: str, values: np.ndarray, records: dict[str, dict[str, int | str]]
) -> None:
    path = root / f"{name}.npy"
    np.save(path, values.astype(np.int16, copy=False))
    records[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")
    metadata = json.loads((args.logits_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(value) for value in metadata["cutoff_days"]]
    validation_logits = np.load(args.logits_dir / "validation_logits.npy", mmap_mode="r")
    target_logits = np.load(args.logits_dir / "target_test_logits.npy", mmap_mode="r")
    validation_labels = np.load(args.logits_dir / "validation_labels.npy")
    target_labels = np.load(args.logits_dir / "target_test_labels.npy")
    exclude_mask = np.load(args.logits_dir / "target_exclude_same_id_mask.npy")
    if exclude_mask.shape != target_labels.shape or exclude_mask.dtype != np.bool_:
        raise ValueError("invalid exclude-same-ID target mask")
    if validation_logits.shape[2] != len(metadata["classes"]):
        raise ValueError("logit class dimension does not match metadata")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    result: dict[str, Any] = {
        "baseline": "source-calibrated HSC on a conservative root-plus-official-leaves tree",
        "source_logits": str(args.logits_dir),
        "hierarchy": "ROOT plus 21 official CatCrops leaves; no intermediate taxonomy",
        "risk_targets": list(RISK_TARGETS),
        "cutoff_days": cutoffs,
        "temperature": {},
        "leaf": {"validation": {}, "target_all": {}, "target_exclude_same_id": {}},
        "static_hsc": {},
        "trajectory": {},
    }
    trajectories: dict[tuple[float, str], list[np.ndarray]] = {}
    leaf_trajectories: dict[str, list[np.ndarray]] = {
        "validation": [],
        "target_all": [],
        "target_exclude_same_id": [],
    }
    for time_index, cutoff in enumerate(cutoffs):
        scale = _fit_inverse_temperature(
            validation_logits[:, time_index], validation_labels, device
        )
        validation = _softmax(
            np.asarray(validation_logits[:, time_index], dtype=np.float32) * scale
        )
        target = _softmax(np.asarray(target_logits[:, time_index], dtype=np.float32) * scale)
        result["temperature"][str(cutoff)] = {
            "inverse_temperature": scale,
            "temperature": 1.0 / scale,
        }
        result["leaf"]["validation"][str(cutoff)] = _leaf_metrics(
            validation, validation_labels
        )
        result["leaf"]["target_all"][str(cutoff)] = _leaf_metrics(target, target_labels)
        result["leaf"]["target_exclude_same_id"][str(cutoff)] = _leaf_metrics(
            target[exclude_mask], target_labels[exclude_mask]
        )
        leaf_trajectories["validation"].append(validation.argmax(axis=1) + 1)
        leaf_trajectories["target_all"].append(target.argmax(axis=1) + 1)
        leaf_trajectories["target_exclude_same_id"].append(
            target[exclude_mask].argmax(axis=1) + 1
        )
        cutoff_result: dict[str, Any] = {}
        for risk in RISK_TARGETS:
            threshold, validation_metrics = _choose_threshold(
                validation, validation_labels, risk
            )
            validation_predictions = _flat_predictions(validation, threshold)
            target_predictions = _flat_predictions(target, threshold)
            key = str(risk)
            cutoff_result[key] = {
                "threshold": threshold,
                "validation": validation_metrics,
                "target_all": _flat_metrics(target_predictions, target_labels),
                "target_exclude_same_id": _flat_metrics(
                    target_predictions[exclude_mask], target_labels[exclude_mask]
                ),
            }
            trajectories.setdefault((risk, "validation"), []).append(validation_predictions)
            trajectories.setdefault((risk, "target_all"), []).append(target_predictions)
            trajectories.setdefault((risk, "target_exclude_same_id"), []).append(
                target_predictions[exclude_mask]
            )
        result["static_hsc"][str(cutoff)] = cutoff_result
        print(json.dumps({"cutoff": cutoff, "inverse_temperature": scale}), flush=True)

    labels_by_split = {
        "validation": validation_labels,
        "target_all": target_labels,
        "target_exclude_same_id": target_labels[exclude_mask],
    }
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_records: dict[str, dict[str, int | str]] = {}
    for split, pieces in leaf_trajectories.items():
        independent = np.stack(pieces, axis=1).astype(np.int32)
        projected = _monotone_projection(independent)
        result["trajectory"].setdefault("leaf_argmax", {})[split] = {
            "independent": _trajectory_metrics(independent, labels_by_split[split], cutoffs),
            "projected": _trajectory_metrics(projected, labels_by_split[split], cutoffs),
        }
        _save_trajectory(args.artifacts_dir, f"leaf_argmax_{split}_independent", independent, artifact_records)
        _save_trajectory(args.artifacts_dir, f"leaf_argmax_{split}_projected", projected, artifact_records)

    for risk in RISK_TARGETS:
        risk_result: dict[str, Any] = {}
        for split, labels in labels_by_split.items():
            independent = np.stack(trajectories[(risk, split)], axis=1)
            projected = _monotone_projection(independent)
            risk_result[split] = {
                "independent": _trajectory_metrics(independent, labels, cutoffs),
                "projected": _trajectory_metrics(projected, labels, cutoffs),
            }
            tag = str(risk).replace(".", "p")
            _save_trajectory(args.artifacts_dir, f"risk_{tag}_{split}_independent", independent, artifact_records)
            _save_trajectory(args.artifacts_dir, f"risk_{tag}_{split}_projected", projected, artifact_records)
        result["trajectory"][str(risk)] = risk_result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    artifact_manifest = {
        "status": "PASS",
        "source_logits": str(args.logits_dir),
        "metrics_sha256": _sha256(args.output),
        "artifacts": artifact_records,
    }
    (args.artifacts_dir / "manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2), encoding="utf-8"
    )
    (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
