"""Evaluate static HSC and monotone-projection Stage 0 baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from ptcr.hsc import EncodedTargets, HcatHierarchy, monotone_tree_projection

RISK_TARGETS = (0.05, 0.10, 0.20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_predictions(
    root: Path, name: str, values: np.ndarray, records: dict[str, dict[str, int | str]]
) -> None:
    path = root / f"{name}.npy"
    np.save(path, values.astype(np.int16, copy=False))
    records[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def _softmax(values: np.ndarray) -> np.ndarray:
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values).astype(np.float32, copy=False)
    return exp / exp.sum(axis=1, keepdims=True)


def _fit_inverse_temperature(
    logits: np.ndarray, labels: np.ndarray, device: torch.device
) -> float:
    """Fit positive inverse temperature with scalar Newton updates."""
    values = torch.as_tensor(np.asarray(logits, dtype=np.float32), device=device)
    targets = torch.as_tensor(labels.astype(np.int64), device=device)
    scale = torch.tensor(1.0, device=device)
    rows = torch.arange(len(targets), device=device)
    for _ in range(20):
        probabilities = torch.softmax(values * scale, dim=1)
        mean = (probabilities * values).sum(dim=1)
        variance = (probabilities * values.square()).sum(dim=1) - mean.square()
        gradient = (mean - values[rows, targets]).mean()
        hessian = variance.mean().clamp_min(1e-8)
        updated = (scale - gradient / hessian).clamp(0.02, 50.0)
        if torch.abs(updated - scale) < 1e-5:
            scale = updated
            break
        scale = updated
    return float(scale.cpu())


def _macro_f1(predictions: np.ndarray, labels: np.ndarray, classes: int) -> float:
    matrix = np.bincount(
        labels * classes + predictions, minlength=classes * classes
    ).reshape(classes, classes)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = true_positive / np.maximum(predicted, 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1[support > 0].mean())


def _leaf_metrics(posterior: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    known = labels >= 0
    predictions = posterior[known].argmax(axis=1)
    return {
        "accuracy": float((predictions == labels[known]).mean()) if known.any() else 0.0,
        "macro_f1": (
            _macro_f1(predictions, labels[known], posterior.shape[1]) if known.any() else 0.0
        ),
        "samples": int(known.sum()),
        "total_samples": len(labels),
        "unknown_label_samples": int((~known).sum()),
    }


def _choose_threshold(
    hierarchy: HcatHierarchy,
    posterior: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    inference: Callable[..., np.ndarray],
    risk_target: float,
) -> tuple[float, dict[str, float]]:
    best: tuple[float, dict[str, float]] | None = None
    for threshold in np.linspace(0.0, 1.0, 51):
        predictions = inference(posterior, float(threshold), probabilities)
        metrics = hierarchy.metrics(predictions, labels)
        if metrics["wrong_branch_rate"] <= risk_target + 1e-12 and (
            best is None
            or metrics["information_coverage"] > best[1]["information_coverage"]
        ):
            best = (float(threshold), metrics)
    if best is None:
        raise RuntimeError("root prediction should always provide a feasible threshold")
    return best


def _trajectory_metrics(
    hierarchy: HcatHierarchy,
    predictions: np.ndarray,
    labels: np.ndarray,
    cutoff_days: list[int],
    encoded_targets: EncodedTargets | None = None,
) -> dict[str, object]:
    per_cutoff: dict[str, dict[str, float | int]] = {}
    correct_specificity: list[float] = []
    correct_by_time: list[np.ndarray] = []
    for time_index, cutoff in enumerate(cutoff_days):
        selected = predictions[:, time_index]
        if encoded_targets is None:
            metrics = hierarchy.metrics(selected, labels)
            correct = hierarchy.descendants[selected, labels]
        else:
            metrics = hierarchy.open_metrics(selected, encoded_targets)
            correct = encoded_targets.correct_nodes[np.arange(len(selected)), selected]
        score = float((correct * hierarchy.information_coverage[selected]).mean())
        metrics["correct_information"] = score
        per_cutoff[str(cutoff)] = metrics
        correct_specificity.append(score)
        correct_by_time.append(correct)
    x = np.array([0, *cutoff_days], dtype=np.float64)
    y = np.array([0.0, *correct_specificity], dtype=np.float64)
    revisions = (predictions[:, 1:] != predictions[:, :-1]).sum(axis=1)
    contradictions = _monotone_violations(hierarchy, predictions)
    transitions = predictions.shape[0] * max(predictions.shape[1] - 1, 0)
    correct_matrix = np.stack(correct_by_time, axis=1)
    prediction_depth = hierarchy.depths[predictions]
    time_to_depth: dict[str, dict[str, float | None]] = {}
    for depth in range(1, int(hierarchy.depths.max()) + 1):
        correct_at_depth = correct_matrix & (prediction_depth >= depth)
        reached = np.logical_and.accumulate(correct_at_depth[:, ::-1], axis=1)[:, ::-1]
        reached_samples = reached.any(axis=1)
        first = reached.argmax(axis=1)
        times = np.asarray(cutoff_days)[first[reached_samples]]
        time_to_depth[str(depth)] = {
            "reached_fraction": float(reached_samples.mean()),
            "median_cutoff_day": float(np.median(times)) if len(times) else None,
        }
    return {
        "per_cutoff": per_cutoff,
        "auc_correct_information_time": float(np.trapezoid(y, x) / x[-1]),
        "mean_revisions": float(revisions.mean()),
        "unchanged_fraction": float((revisions == 0).mean()),
        "branch_contradictions": contradictions,
        "branch_contradiction_fraction": contradictions / max(transitions, 1),
        "time_to_depth": time_to_depth,
    }


def _manifest_codes(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        return tuple(row["hcat"] for row in csv.DictReader(handle))


def _monotone_violations(hierarchy: HcatHierarchy, predictions: np.ndarray) -> int:
    violations = 0
    pairs, counts = np.unique(
        np.stack([predictions[:, :-1].ravel(), predictions[:, 1:].ravel()], axis=1),
        axis=0,
        return_counts=True,
    )
    for (earlier, later), count in zip(pairs, counts):
        cursor = int(later)
        while cursor >= 0 and cursor != int(earlier):
            cursor = int(hierarchy.parent[cursor])
        if cursor < 0:
            violations += int(count)
    return violations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.artifacts_dir is not None and args.artifacts_dir.exists() and any(
        args.artifacts_dir.iterdir()
    ):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")
    metadata = json.loads((args.logits_dir / "metadata.json").read_text(encoding="utf-8"))
    classes = tuple(metadata["classes"])
    cutoffs = [int(value) for value in metadata["cutoff_days"]]
    validation_logits = np.load(args.logits_dir / "validation_logits.npy", mmap_mode="r")
    target_logits = np.load(args.logits_dir / "target_test_logits.npy", mmap_mode="r")
    validation_labels = np.load(args.logits_dir / "validation_labels.npy")
    target_labels = np.load(args.logits_dir / "target_test_labels.npy")
    hierarchy = HcatHierarchy.from_classes(classes)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    target_encoding: EncodedTargets | None = None
    if (target_labels < 0).any():
        target_codes = _manifest_codes(args.logits_dir / "target_test_manifest.csv")
        if len(target_codes) != len(target_labels):
            raise ValueError("target manifest and logits have inconsistent lengths")
        target_encoding = hierarchy.encode_targets(target_codes)

    open_target_oracle = None
    if target_encoding is not None:
        open_target_oracle = hierarchy.open_metrics(
            target_encoding.deepest_supported, target_encoding
        )

    result: dict[str, object] = {
        "source_logits": str(args.logits_dir),
        "risk_targets": RISK_TARGETS,
        "cutoff_days": cutoffs,
        "leaf": {"validation": {}, "target_test": {}},
        "static_hsc": {},
        "monotone_projection": {},
        "temperature": {},
        "open_target": target_encoding is not None,
        "open_target_label_space_oracle": open_target_oracle,
    }
    trajectory_predictions: dict[tuple[str, float, str], list[np.ndarray]] = {}
    leaf_predictions: dict[str, list[np.ndarray]] = {"validation": [], "target_test": []}
    rules = {"climbing": hierarchy.climbing, "max_coverage": hierarchy.max_coverage}

    for time_index, cutoff in enumerate(cutoffs):
        scale = _fit_inverse_temperature(
            validation_logits[:, time_index], validation_labels, device
        )
        result["temperature"][str(cutoff)] = {  # type: ignore[index]
            "inverse_temperature": scale,
            "temperature": 1.0 / scale,
        }
        validation_posterior = _softmax(
            np.asarray(validation_logits[:, time_index], dtype=np.float32) * scale
        )
        target_posterior = _softmax(
            np.asarray(target_logits[:, time_index], dtype=np.float32) * scale
        )
        result["leaf"]["validation"][str(cutoff)] = _leaf_metrics(  # type: ignore[index]
            validation_posterior, validation_labels
        )
        result["leaf"]["target_test"][str(cutoff)] = _leaf_metrics(  # type: ignore[index]
            target_posterior, target_labels
        )
        leaf_predictions["validation"].append(
            hierarchy.leaf_indices[validation_posterior.argmax(axis=1)]
        )
        leaf_predictions["target_test"].append(
            hierarchy.leaf_indices[target_posterior.argmax(axis=1)]
        )
        validation_probabilities = hierarchy.node_probabilities(validation_posterior)
        target_probabilities = hierarchy.node_probabilities(target_posterior)
        cutoff_result: dict[str, object] = {}
        for rule_name, inference in rules.items():
            rule_result: dict[str, object] = {}
            for risk_target in RISK_TARGETS:
                threshold, validation_metrics = _choose_threshold(
                    hierarchy,
                    validation_posterior,
                    validation_labels,
                    validation_probabilities,
                    inference,
                    risk_target,
                )
                validation_predictions = inference(
                    validation_posterior, threshold, validation_probabilities
                )
                target_predictions = inference(target_posterior, threshold, target_probabilities)
                target_metrics = (
                    hierarchy.open_metrics(target_predictions, target_encoding)
                    if target_encoding is not None
                    else hierarchy.metrics(target_predictions, target_labels)
                )
                key = str(risk_target)
                rule_result[key] = {
                    "threshold": threshold,
                    "validation": validation_metrics,
                    "target_test": target_metrics,
                }
                validation_key = (rule_name, risk_target, "validation")
                target_key = (rule_name, risk_target, "target_test")
                trajectory_predictions.setdefault(validation_key, []).append(
                    validation_predictions
                )
                trajectory_predictions.setdefault(target_key, []).append(target_predictions)
            cutoff_result[rule_name] = rule_result
        result["static_hsc"][str(cutoff)] = cutoff_result  # type: ignore[index]
        print(json.dumps({"cutoff": cutoff, "inverse_temperature": scale}), flush=True)

    artifact_records: dict[str, dict[str, int | str]] = {}
    if args.artifacts_dir is not None:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    leaf_result: dict[str, object] = {}
    for split, labels in (("validation", validation_labels), ("target_test", target_labels)):
        independent = np.stack(leaf_predictions[split], axis=1)
        encoded = target_encoding if split == "target_test" else None
        projected = monotone_tree_projection(hierarchy, independent)
        leaf_result[split] = {
            "independent": _trajectory_metrics(hierarchy, independent, labels, cutoffs, encoded),
            "projected": _trajectory_metrics(hierarchy, projected, labels, cutoffs, encoded),
        }
        if args.artifacts_dir is not None:
            _save_predictions(
                args.artifacts_dir, f"leaf_argmax_{split}_independent", independent, artifact_records
            )
            _save_predictions(
                args.artifacts_dir, f"leaf_argmax_{split}_projected", projected, artifact_records
            )
    result["monotone_projection"]["leaf_argmax"] = leaf_result  # type: ignore[index]

    for rule_name in rules:
        rule_result = {}
        for risk_target in RISK_TARGETS:
            risk_result = {}
            splits = (("validation", validation_labels), ("target_test", target_labels))
            for split, labels in splits:
                static = np.stack(trajectory_predictions[(rule_name, risk_target, split)], axis=1)
                encoded = target_encoding if split == "target_test" else None
                static_metrics = _trajectory_metrics(
                    hierarchy, static, labels, cutoffs, encoded
                )
                projected = monotone_tree_projection(hierarchy, static)
                projected_metrics = _trajectory_metrics(
                    hierarchy, projected, labels, cutoffs, encoded
                )
                projected_metrics["monotone_violations"] = _monotone_violations(
                    hierarchy, projected
                )
                risk_result[split] = {
                    "independent": static_metrics,
                    "projected": projected_metrics,
                }
                if args.artifacts_dir is not None:
                    tag = str(risk_target).replace(".", "p")
                    _save_predictions(
                        args.artifacts_dir,
                        f"{rule_name}_risk_{tag}_{split}_independent",
                        static,
                        artifact_records,
                    )
                    _save_predictions(
                        args.artifacts_dir,
                        f"{rule_name}_risk_{tag}_{split}_projected",
                        projected,
                        artifact_records,
                    )
            rule_result[str(risk_target)] = risk_result
        result["monotone_projection"][rule_name] = rule_result  # type: ignore[index]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.artifacts_dir is not None:
        manifest = {
            "status": "PASS",
            "source_logits": str(args.logits_dir),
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
