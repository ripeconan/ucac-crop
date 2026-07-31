"""Evaluate frozen ZueriCrop backbones at causal acquisition-index prefixes."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.pack_zuericrop_retained import sha256_file
from ptcr.train_zuericrop_backbone import TIERS, git_state
from ptcr.zuericrop_data import ZueriCropPackDataset, build_loader
from ptcr.zuericrop_metrics import (
    InstanceVoteAccumulator,
    add_confusion,
    metrics_from_confusion,
    rare_class_metrics,
)
from ptcr.zuericrop_models import build_zuericrop_model


def normalized_cutoff_indices(total_steps: int, cutoff_count: int = 12) -> np.ndarray:
    """Right-edge indices for equal-width bins over an undated acquisition axis."""

    if total_steps < 1 or cutoff_count < 1:
        raise ValueError("total_steps and cutoff_count must be positive")
    if cutoff_count > total_steps:
        raise ValueError("cutoff_count cannot exceed total_steps")
    indices = np.ceil(np.arange(1, cutoff_count + 1) * total_steps / cutoff_count).astype(int) - 1
    if len(np.unique(indices)) != cutoff_count or indices[-1] != total_steps - 1:
        raise RuntimeError("cutoff construction did not produce unique bins ending at full season")
    return indices


def equal_width_prefix_auc(values: list[float]) -> float:
    """Right-edge Riemann AUC on [0,1] for equal-width frozen cutoffs."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("prefix metric values must be a finite non-empty vector")
    return float(array.mean())


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


@torch.inference_mode()
def evaluate_role(
    model: torch.nn.Module,
    dataset: ZueriCropPackDataset,
    *,
    device: torch.device,
    batch_size: int,
    workers: int,
    amp: bool,
    cutoff_count: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    loader = build_loader(
        dataset,
        batch_size=batch_size,
        workers=workers,
        seed=20260730 + {"validation": 1, "test": 2}[dataset.role],
        shuffle=False,
    )
    total_steps = int(dataset[0]["image"].shape[0])
    cutoff_indices = normalized_cutoff_indices(total_steps, cutoff_count)
    class_counts = {tier: len(dataset.class_names[tier]) for tier in TIERS}
    confusion = {
        tier: [
            np.zeros((class_counts[tier], class_counts[tier]), dtype=np.int64)
            for _ in cutoff_indices
        ]
        for tier in TIERS
    }
    instances = {
        tier: [InstanceVoteAccumulator(class_counts[tier]) for _ in cutoff_indices]
        for tier in TIERS
    }
    batches = 0
    model.eval()
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outputs = model(image, return_prefixes=True)
        instance_mask = batch["instance"].numpy()
        for tier in TIERS:
            truth = batch[tier].numpy()
            selected = outputs[tier][:, cutoff_indices]
            prediction = selected.argmax(dim=2).cpu().numpy()
            for position in range(len(cutoff_indices)):
                add_confusion(confusion[tier][position], truth, prediction[:, position])
                instances[tier][position].update(
                    truth, prediction[:, position], instance_mask
                )
        batches += 1
    if not batches:
        raise RuntimeError(f"empty {dataset.role} loader")

    train_support = {tier: dataset.train_pixel_support(tier) for tier in TIERS}
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    fine_target_ties = instances["fine"][0].target_tie_ids()
    for position, cutoff_index in enumerate(cutoff_indices):
        row: dict[str, Any] = {
            "cutoff_index": int(cutoff_index),
            "observed_steps": int(cutoff_index + 1),
            "observed_fraction": float((cutoff_index + 1) / total_steps),
            "tiers": {},
        }
        for tier in TIERS:
            pixel = metrics_from_confusion(confusion[tier][position])
            instance_confusion, instance_audit = instances[tier][position].result(
                exclude_target_ids=fine_target_ties
            )
            instance_metric = metrics_from_confusion(instance_confusion)
            tier_result: dict[str, Any] = {
                "pixel_weighted": pixel,
                "instance_weighted": instance_metric,
                "instance_target_audit": instance_audit,
            }
            if tier == "fine":
                tier_result["rare_classes"] = rare_class_metrics(
                    pixel, train_support[tier], dataset.class_names[tier]
                )
            row["tiers"][tier] = tier_result
            arrays[f"{tier}_pixel_confusion_{position:02d}"] = confusion[tier][position]
            arrays[f"{tier}_instance_confusion_{position:02d}"] = instance_confusion
        rows.append(row)

    auc: dict[str, Any] = {}
    for tier in TIERS:
        auc[tier] = {}
        for weighting in ("pixel_weighted", "instance_weighted"):
            auc[tier][weighting] = {
                metric: equal_width_prefix_auc(
                    [row["tiers"][tier][weighting][metric] for row in rows]
                )
                for metric in ("macro_f1", "mean_iou", "overall_accuracy")
            }
    return (
        {
            "role": dataset.role,
            "samples": len(dataset),
            "total_acquisition_steps": total_steps,
            "cutoff_semantics": (
                "12 equal-width right-edge bins on normalized acquisition index; "
                "exact dates are unavailable"
            ),
            "rows": rows,
            "auc": auc,
        },
        arrays,
    )


def _sanity_against_full_season(
    prefix: dict[str, Any], reference: dict[str, Any], *, tolerance: float
) -> dict[str, Any]:
    final = prefix["rows"][-1]["tiers"]
    comparisons: dict[str, Any] = {}
    for tier in TIERS:
        comparisons[tier] = {}
        for weighting in ("pixel_weighted", "instance_weighted"):
            comparisons[tier][weighting] = {}
            for metric in ("macro_f1", "mean_iou", "overall_accuracy"):
                actual = float(final[tier][weighting][metric])
                expected = float(reference["tiers"][tier][weighting][metric])
                difference = actual - expected
                if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.0):
                    raise RuntimeError(
                        f"final-prefix sanity failed for {tier}/{weighting}/{metric}: "
                        f"actual={actual}, expected={expected}, difference={difference}"
                    )
                comparisons[tier][weighting][metric] = {
                    "actual": actual,
                    "expected": expected,
                    "difference": difference,
                }
    return {"status": "PASS", "absolute_tolerance": tolerance, "comparisons": comparisons}


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint).resolve()
    run_dir = checkpoint_path.parent
    config_path = run_dir / "config.json"
    reference_path = run_dir / "result.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pack_path = Path(config["pack"])
    channels = tuple(int(value) for value in config["channels"])
    datasets = {
        role: ZueriCropPackDataset(
            pack_path,
            role,  # type: ignore[arg-type]
            test_fold=int(config["fold"]),
            channels=channels,
            time_stride=int(config["time_stride"]),
            augment=False,
        )
        for role in ("validation", "test")
    }
    class_counts = {
        tier: len(datasets["validation"].class_names[tier]) for tier in TIERS
    }
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = build_zuericrop_model(
        str(config["architecture"]),
        len(channels),
        class_counts,
        fine_to_middle=torch.from_numpy(datasets["validation"].fine_to_middle),
        fine_to_coarse=torch.from_numpy(datasets["validation"].fine_to_coarse),
        hidden_dim=int(config["hidden_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    amp = bool(config["amp"] and device.type == "cuda")
    started = time.time()
    role_results: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for role, dataset in datasets.items():
        role_result, role_arrays = evaluate_role(
            model,
            dataset,
            device=device,
            batch_size=args.batch_size,
            workers=args.workers,
            amp=amp,
            cutoff_count=args.cutoff_count,
        )
        role_result["full_season_sanity"] = _sanity_against_full_season(
            role_result, reference[role], tolerance=args.sanity_tolerance
        )
        role_results[role] = role_result
        arrays.update({f"{role}_{key}": value for key, value in role_arrays.items()})
    arrays_path = output_dir / "prefix_confusions.npz"
    np.savez_compressed(arrays_path, **arrays)
    result = {
        "schema_version": 1,
        "status": "complete",
        "claim_scope": (
            "crop-dense component-safe ZueriCrop pilot; normalized acquisition-index "
            "progressive recognition only; no previous-crop/rotation estimand"
        ),
        "architecture": config["architecture"],
        "fold": config["fold"],
        "seed": config["seed"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "parent_result": str(reference_path.resolve()),
        "parent_result_sha256": sha256_file(reference_path),
        "pack": str(pack_path.resolve()),
        "pack_sha256": config["pack_sha256"],
        "split_sha256": config["split_sha256"],
        "code": git_state(),
        "roles": role_results,
        "arrays": str(arrays_path.resolve()),
        "arrays_sha256": sha256_file(arrays_path),
        "elapsed_seconds": time.time() - started,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result_path = output_dir / "result.json"
    _atomic_json(result_path, result)
    success = {
        "result_sha256": sha256_file(result_path),
        "arrays_sha256": result["arrays_sha256"],
        "checkpoint_sha256": result["checkpoint_sha256"],
    }
    _atomic_json(output_dir / "_SUCCESS", success)
    for dataset in datasets.values():
        dataset.close()
    print(json.dumps({"status": "complete", "result": str(result_path)}, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--checkpoint", required=True)
    value.add_argument("--output", required=True)
    value.add_argument("--device", default="")
    value.add_argument("--batch-size", type=int, default=4)
    value.add_argument("--workers", type=int, default=4)
    value.add_argument("--cutoff-count", type=int, default=12)
    value.add_argument("--sanity-tolerance", type=float, default=2e-5)
    return value


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
