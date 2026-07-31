"""Read-only schema and hierarchy audit for the ZueriCrop HDF5 release."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_DATASETS = ("data", "gt", "gt_instance")
OFFICIAL_FOREGROUND_THRESHOLD = 0.9


def audit_labels(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"GT", "LNF_code", "1st_tier", "2nd_tier", "3rd_tier", "4th_tier_ENG"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("ZueriCrop labels.csv is missing required hierarchy columns")
    gt = [int(row["GT"]) for row in rows]
    if len(gt) != len(set(gt)):
        raise ValueError("ZueriCrop GT identifiers are not unique")
    selected = [
        row
        for row in rows
        if row["1st_tier"] == "Vegetation" and row["4th_tier_ENG"].strip()
    ]
    tiers = {}
    for column in ("1st_tier", "2nd_tier", "3rd_tier", "4th_tier_ENG"):
        values = sorted({row[column].strip() for row in selected if row[column].strip()})
        tiers[column] = {"classes": len(values), "values": values}
    return {
        "rows": len(rows),
        "gt_min": min(gt),
        "gt_max": max(gt),
        "gt_values": sorted(gt),
        "paper_selection_rows": len(selected),
        "paper_fine_classes": tiers["4th_tier_ENG"]["classes"],
        "paper_selection_rule": "1st_tier == Vegetation and non-empty 4th_tier_ENG",
        "tiers": tiers,
    }


def official_fold_summary(foreground_fraction: np.ndarray) -> dict[str, Any]:
    """Reproduce the upstream contiguous five-fold split after foreground filtering."""

    fractions = np.asarray(foreground_fraction, dtype=np.float64)
    if fractions.ndim != 1 or not len(fractions):
        raise ValueError("foreground fractions must be a non-empty vector")
    if not np.isfinite(fractions).all() or ((fractions < 0) | (fractions > 1)).any():
        raise ValueError("foreground fractions must be finite values in [0, 1]")
    valid = fractions >= OFFICIAL_FOREGROUND_THRESHOLD
    samples = len(fractions)
    folds: dict[str, dict[str, int]] = {}
    for fold in range(1, 6):
        start = int(samples * (fold - 1) * 0.2)
        stop = int(samples * fold * 0.2)
        test_valid = int(valid[start:stop].sum())
        folds[str(fold)] = {
            "start": start,
            "stop": stop,
            "raw_test_samples": stop - start,
            "valid_test_samples": test_valid,
            "valid_train_samples": int(valid.sum()) - test_valid,
        }
    return {
        "split": "upstream contiguous five-fold indices",
        "foreground_threshold": OFFICIAL_FOREGROUND_THRESHOLD,
        "valid_samples": int(valid.sum()),
        "filtered_samples": int((~valid).sum()),
        "foreground_fraction_min": float(fractions.min()),
        "foreground_fraction_mean": float(fractions.mean()),
        "foreground_fraction_max": float(fractions.max()),
        "folds": folds,
    }


def _instance_fold_summary(
    dataset: Any,
    samples: int,
    included: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check whether any non-background instance identifier crosses a fold."""

    seen: set[int] = set()
    cross_fold: set[int] = set()
    folds: dict[str, dict[str, int]] = {}
    if included is None:
        included = np.ones(samples, dtype=bool)
    if included.shape != (samples,):
        raise ValueError("instance inclusion mask has the wrong shape")
    for fold in range(1, 6):
        start = int(samples * (fold - 1) * 0.2)
        stop = int(samples * fold * 0.2)
        identifiers: set[int] = set()
        for batch_start in range(start, stop, 256):
            batch_stop = min(batch_start + 256, stop)
            keep = included[batch_start:batch_stop]
            if not keep.any():
                continue
            values = np.asarray(dataset[batch_start:batch_stop, ..., 0])[keep]
            identifiers.update(map(int, np.unique(values)))
        identifiers.discard(0)
        overlap = seen & identifiers
        cross_fold.update(overlap)
        folds[str(fold)] = {
            "unique_non_background_instances": len(identifiers),
            "shared_with_earlier_folds": len(overlap),
        }
        seen.update(identifiers)
    return {
        "unique_non_background_instances": len(seen),
        "cross_fold_instances": len(cross_fold),
        "cross_fold_instance_examples": sorted(cross_fold)[:20],
        "folds": folds,
    }


def audit_zuericrop(
    hdf5_path: Path,
    labels_path: Path,
    *,
    sample_count: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect metadata and a deterministic sample without scanning 41 GB."""

    import h5py

    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    datasets: dict[str, Any] = {}
    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as handle:

        def record(name: str, item: Any) -> None:
            if isinstance(item, h5py.Dataset):
                datasets[name] = {
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                    "chunks": list(item.chunks) if item.chunks else None,
                    "compression": item.compression,
                }

        handle.visititems(record)
        missing = [name for name in REQUIRED_DATASETS if name not in handle]
        if missing:
            raise ValueError(f"ZueriCrop HDF5 is missing required datasets: {missing}")
        samples = int(handle["data"].shape[0])
        inconsistent = {
            name: int(handle[name].shape[0])
            for name in REQUIRED_DATASETS
            if int(handle[name].shape[0]) != samples
        }
        if inconsistent:
            raise ValueError(f"inconsistent ZueriCrop sample dimensions: {inconsistent}")
        data_shape = handle["data"].shape
        gt_shape = handle["gt"].shape
        instance_shape = handle["gt_instance"].shape
        if len(data_shape) != 5 or data_shape[-1] != 9:
            raise ValueError(f"unexpected ZueriCrop data shape: {data_shape}")
        if len(gt_shape) != 4 or gt_shape[-1] != 1:
            raise ValueError(f"unexpected ZueriCrop gt shape: {gt_shape}")
        if instance_shape != gt_shape:
            raise ValueError("ZueriCrop semantic and instance masks have different shapes")
        if data_shape[2:4] != gt_shape[1:3]:
            raise ValueError("ZueriCrop imagery and masks have different spatial shapes")

        foreground_fraction = np.empty(samples, dtype=np.float64)
        for start in range(0, samples, 256):
            stop = min(start + 256, samples)
            masks = np.asarray(handle["gt"][start:stop, ..., 0])
            spatial_axes = tuple(range(1, masks.ndim))
            spatial_pixels = int(np.prod(masks.shape[1:]))
            foreground_fraction[start:stop] = (
                np.count_nonzero(masks, axis=spatial_axes) / spatial_pixels
            )
        instance_folds = {
            "all_samples": _instance_fold_summary(handle["gt_instance"], samples),
            "official_valid_samples": _instance_fold_summary(
                handle["gt_instance"],
                samples,
                foreground_fraction >= OFFICIAL_FOREGROUND_THRESHOLD,
            ),
        }
        generator = np.random.default_rng(seed)
        indices = np.sort(
            generator.choice(samples, size=min(samples, sample_count), replace=False)
        )
        non_finite_samples = 0
        gt_values: set[int] = set()
        instance_values: set[int] = set()
        for index in indices:
            data = np.asarray(handle["data"][int(index)])
            gt = np.asarray(handle["gt"][int(index)])
            instances = np.asarray(handle["gt_instance"][int(index)])
            non_finite_samples += int(not np.isfinite(data).all())
            gt_values.update(map(int, np.unique(gt)))
            instance_values.update(map(int, np.unique(instances)))

    label_hierarchy = audit_labels(labels_path)
    unexpected_gt = gt_values - {0, *label_hierarchy["gt_values"]}
    if unexpected_gt:
        raise ValueError(f"sampled masks contain unknown GT values: {sorted(unexpected_gt)}")

    return {
        "hdf5": str(hdf5_path.resolve()),
        "hdf5_bytes": hdf5_path.stat().st_size,
        "labels": str(labels_path.resolve()),
        "datasets": datasets,
        "samples": samples,
        "sample_audit": {
            "seed": seed,
            "indices": indices.tolist(),
            "non_finite_samples": non_finite_samples,
            "observed_gt_values": sorted(gt_values),
            "observed_instance_min": min(instance_values),
            "observed_instance_max": max(instance_values),
        },
        "official_protocol": {
            **official_fold_summary(foreground_fraction),
            "instance_leakage_audit": instance_folds,
        },
        "label_hierarchy": label_hierarchy,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.hdf5 is None:
        result = {
            "labels": str(args.labels.resolve()),
            "label_hierarchy": audit_labels(args.labels),
        }
    else:
        result = audit_zuericrop(
            args.hdf5,
            args.labels,
            sample_count=args.sample_count,
            seed=args.seed,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "samples": result.get("samples"),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
