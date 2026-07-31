"""Audit semantic class balance in a frozen ZueriCrop group split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def group_split_integrity(
    folds: np.ndarray, groups: np.ndarray, *, fold_count: int = 5
) -> dict[str, Any]:
    """Report whether any declared connected component crosses folds."""

    assignment = np.asarray(folds)
    group_assignment = np.asarray(groups)
    if assignment.ndim != 1 or group_assignment.shape != assignment.shape:
        raise ValueError("fold and group assignments must be matching vectors")
    if (assignment < 0).any() or (assignment >= fold_count).any():
        raise ValueError("fold assignment points outside the declared fold count")
    unique_groups = np.unique(group_assignment)
    crossing = [
        int(group)
        for group in unique_groups
        if np.unique(assignment[group_assignment == group]).size != 1
    ]
    return {
        "connected_components": len(unique_groups),
        "cross_fold_components": len(crossing),
        "cross_fold_component_ids": crossing,
        "fold_component_counts": [
            int(np.unique(group_assignment[assignment == fold]).size) for fold in range(fold_count)
        ],
    }


def fold_class_balance(
    pixel_counts: np.ndarray,
    folds: np.ndarray,
    names: list[str],
    *,
    groups: np.ndarray | None = None,
    fold_count: int = 5,
) -> dict[str, Any]:
    """Summarize pixel and patch support for each semantic class by fold."""

    counts = np.asarray(pixel_counts)
    assignment = np.asarray(folds)
    if counts.ndim != 2 or counts.shape[0] != len(assignment):
        raise ValueError("pixel counts and fold assignments must share the sample axis")
    if counts.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("class names must be unique and match the count width")
    if (counts < 0).any() or assignment.shape != (len(counts),):
        raise ValueError("pixel counts must be non-negative and folds must be a vector")
    if (assignment < 0).any() or (assignment >= fold_count).any():
        raise ValueError("fold assignment points outside the declared fold count")
    group_assignment = None if groups is None else np.asarray(groups)
    if group_assignment is not None and group_assignment.shape != assignment.shape:
        raise ValueError("groups must match the fold assignment shape")

    classes: dict[str, Any] = {}
    missing_any: list[str] = []
    absent_global: list[str] = []
    structurally_limited: list[str] = []
    avoidably_missing: list[str] = []
    largest_shares: list[float] = []
    for class_index, name in enumerate(names):
        fold_pixels = [
            int(counts[assignment == fold, class_index].sum()) for fold in range(fold_count)
        ]
        fold_patches = [
            int((counts[assignment == fold, class_index] > 0).sum()) for fold in range(fold_count)
        ]
        total = sum(fold_pixels)
        present = sum(value > 0 for value in fold_pixels)
        largest_share = max(fold_pixels) / total if total else None
        supporting_groups = (
            int(np.unique(group_assignment[counts[:, class_index] > 0]).size)
            if group_assignment is not None
            else None
        )
        maximum_possible_present_folds = (
            min(fold_count, supporting_groups) if supporting_groups is not None else None
        )
        if total == 0:
            absent_global.append(name)
        elif present < fold_count:
            missing_any.append(name)
            if supporting_groups is not None:
                if maximum_possible_present_folds < fold_count:
                    structurally_limited.append(name)
                else:
                    avoidably_missing.append(name)
        if largest_share is not None:
            largest_shares.append(largest_share)
        classes[name] = {
            "total_pixels": total,
            "fold_pixels": fold_pixels,
            "fold_patches": fold_patches,
            "present_folds": present,
            "supporting_groups": supporting_groups,
            "maximum_possible_present_folds": maximum_possible_present_folds,
            "largest_fold_pixel_fraction": largest_share,
        }
    return {
        "declared_classes": len(names),
        "classes_with_pixels": len(names) - len(absent_global),
        "classes_present_all_folds": len(names) - len(absent_global) - len(missing_any),
        "absent_globally": absent_global,
        "missing_from_at_least_one_fold": missing_any,
        "structurally_unable_to_cover_all_folds": structurally_limited,
        "misses_folds_despite_at_least_five_supporting_groups": avoidably_missing,
        "maximum_largest_fold_pixel_fraction": max(largest_shares, default=None),
        "median_largest_fold_pixel_fraction": (
            float(np.median(largest_shares)) if largest_shares else None
        ),
        "classes": classes,
    }


def selected_labels(path: Path) -> tuple[list[int], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows if row["1st_tier"] == "Vegetation" and row["4th_tier_ENG"].strip()
    ]
    return (
        [int(row["GT"]) for row in selected],
        [row["4th_tier_ENG"].strip() for row in selected],
    )


def audit_group_balance(
    hdf5_path: Path,
    labels_path: Path,
    split_path: Path,
    output: Path,
) -> dict[str, Any]:
    """Read semantic masks only and audit the frozen group split by class."""

    import h5py

    split = np.load(split_path)
    sample_index = np.asarray(split["sample_index"], dtype=np.int64)
    folds = np.asarray(split["fold"], dtype=np.int8)
    groups = np.asarray(split["component_id"], dtype=np.int64)
    if sample_index.ndim != 1 or folds.shape != sample_index.shape:
        raise ValueError("split artifact has inconsistent sample/fold vectors")
    if groups.shape != sample_index.shape:
        raise ValueError("split artifact has inconsistent sample/component vectors")
    if len(np.unique(sample_index)) != len(sample_index) or (np.diff(sample_index) <= 0).any():
        raise ValueError("split sample indices must be unique and strictly increasing")

    gt_ids, fine_for_gt = selected_labels(labels_path)
    gt_names = [str(value) for value in gt_ids]
    gt_lookup = {value: index for index, value in enumerate(gt_ids)}
    fine_names = sorted(set(fine_for_gt))
    fine_lookup = {name: index for index, name in enumerate(fine_names)}
    gt_to_fine = np.asarray([fine_lookup[name] for name in fine_for_gt], dtype=np.int32)
    raw_counts = np.zeros((len(sample_index), len(gt_ids)), dtype=np.int64)

    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as handle:
        dataset = handle["gt"]
        if sample_index[-1] >= dataset.shape[0]:
            raise ValueError("split sample index points outside the HDF5 dataset")
        for start in range(0, len(sample_index), 256):
            stop = min(start + 256, len(sample_index))
            masks = np.asarray(dataset[sample_index[start:stop], ..., 0])
            for offset, mask in enumerate(masks):
                values, counts = np.unique(mask, return_counts=True)
                row = start + offset
                for value, count in zip(values, counts):
                    column = gt_lookup.get(int(value))
                    if column is not None:
                        raw_counts[row, column] = int(count)

    fine_counts = np.zeros((len(sample_index), len(fine_names)), dtype=np.int64)
    for gt_index, fine_index in enumerate(gt_to_fine):
        fine_counts[:, fine_index] += raw_counts[:, gt_index]
    result = {
        "hdf5": str(hdf5_path.resolve()),
        "labels": str(labels_path.resolve()),
        "split": str(split_path.resolve()),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "samples": len(sample_index),
        "fold_sample_counts": np.bincount(folds, minlength=5).tolist(),
        "group_split_integrity": group_split_integrity(folds, groups),
        "selected_gt_identifier_balance": fold_class_balance(
            raw_counts, folds, gt_names, groups=groups
        ),
        "fine_class_balance": fold_class_balance(fine_counts, folds, fine_names, groups=groups),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output)}))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_group_balance(args.hdf5, args.labels, args.split, args.output)


if __name__ == "__main__":
    main()
