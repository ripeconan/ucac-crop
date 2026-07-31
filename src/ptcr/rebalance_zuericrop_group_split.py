"""Build class-balanced ZueriCrop folds without breaking instance components."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ptcr.audit_zuericrop_group_balance import selected_labels


def assign_balanced_group_folds(
    pixel_counts: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int = 5,
    time_limit: float = 300.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Use a deterministic MILP to balance classes and samples across groups."""

    counts = np.asarray(pixel_counts, dtype=np.float64)
    group_ids = np.asarray(groups)
    if counts.ndim != 2 or group_ids.shape != (len(counts),):
        raise ValueError("pixel counts and groups must share the sample axis")
    if (counts < 0).any() or folds < 2:
        raise ValueError("pixel counts must be non-negative and folds at least two")
    unique_groups, inverse = np.unique(group_ids, return_inverse=True)
    group_count = len(unique_groups)
    if group_count < folds:
        raise ValueError("at least one group is required per fold")

    class_count = counts.shape[1]
    group_samples = np.bincount(inverse, minlength=group_count).astype(np.float64)
    group_pixels = np.zeros((group_count, class_count), dtype=np.float64)
    group_patches = np.zeros((group_count, class_count), dtype=np.float64)
    np.add.at(group_pixels, inverse, counts)
    np.add.at(group_patches, inverse, counts > 0)
    group_presence = group_patches > 0
    supporting_groups = group_presence.sum(axis=0)
    active_classes = np.flatnonzero(group_pixels.sum(axis=0) > 0)
    feasible_classes = active_classes[supporting_groups[active_classes] >= folds]
    limited_classes = active_classes[supporting_groups[active_classes] < folds]

    x_size = group_count * folds
    y_size = len(limited_classes) * folds
    deviation_size = len(active_classes) * folds
    pixel_pos_start = x_size + y_size
    pixel_neg_start = pixel_pos_start + deviation_size
    patch_pos_start = pixel_neg_start + deviation_size
    patch_neg_start = patch_pos_start + deviation_size
    variable_count = patch_neg_start + deviation_size

    objective = np.zeros(variable_count, dtype=np.float64)
    if y_size:
        objective[x_size : x_size + y_size] = -100.0
    objective[pixel_pos_start:pixel_neg_start] = 1.0
    objective[pixel_neg_start:patch_pos_start] = 1.0
    objective[patch_pos_start:patch_neg_start] = 0.5
    objective[patch_neg_start:] = 0.5

    lower = np.zeros(variable_count, dtype=np.float64)
    upper = np.full(variable_count, np.inf, dtype=np.float64)
    upper[: x_size + y_size] = 1.0
    integrality = np.zeros(variable_count, dtype=np.int8)
    integrality[: x_size + y_size] = 1

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    constraint_lower: list[float] = []
    constraint_upper: list[float] = []

    def add_constraint(coefficients: list[tuple[int, float]], low: float, high: float) -> None:
        row = len(constraint_lower)
        for column, value in coefficients:
            rows.append(row)
            columns.append(column)
            values.append(value)
        constraint_lower.append(low)
        constraint_upper.append(high)

    def x_index(group: int, fold: int) -> int:
        return group * folds + fold

    for group in range(group_count):
        add_constraint([(x_index(group, fold), 1.0) for fold in range(folds)], 1.0, 1.0)

    target_low = float(len(counts) // folds)
    target_high = float((len(counts) + folds - 1) // folds)
    for fold in range(folds):
        add_constraint(
            [(x_index(group, fold), group_samples[group]) for group in range(group_count)],
            target_low,
            target_high,
        )

    group_target_low = float(max(1, group_count // folds - 5))
    group_target_high = float((group_count + folds - 1) // folds + 5)
    for fold in range(folds):
        add_constraint(
            [(x_index(group, fold), 1.0) for group in range(group_count)],
            group_target_low,
            group_target_high,
        )

    for class_index in feasible_classes:
        supporting = np.flatnonzero(group_presence[:, class_index])
        for fold in range(folds):
            add_constraint(
                [(x_index(int(group), fold), 1.0) for group in supporting],
                1.0,
                np.inf,
            )

    for limited_position, class_index in enumerate(limited_classes):
        supporting = np.flatnonzero(group_presence[:, class_index])
        for fold in range(folds):
            y_index = x_size + limited_position * folds + fold
            coefficients = [(y_index, 1.0)] + [
                (x_index(int(group), fold), -1.0) for group in supporting
            ]
            add_constraint(coefficients, -np.inf, 0.0)

    for active_position, class_index in enumerate(active_classes):
        pixel_total = group_pixels[:, class_index].sum()
        patch_total = group_patches[:, class_index].sum()
        pixel_groups = np.flatnonzero(group_pixels[:, class_index])
        patch_groups = np.flatnonzero(group_patches[:, class_index])
        for fold in range(folds):
            offset = active_position * folds + fold
            pixel_coefficients = [
                (
                    x_index(int(group), fold),
                    float(group_pixels[group, class_index] / pixel_total),
                )
                for group in pixel_groups
            ]
            pixel_coefficients.extend(
                [(pixel_pos_start + offset, -1.0), (pixel_neg_start + offset, 1.0)]
            )
            add_constraint(pixel_coefficients, 1.0 / folds, 1.0 / folds)

            patch_coefficients = [
                (
                    x_index(int(group), fold),
                    float(group_patches[group, class_index] / patch_total),
                )
                for group in patch_groups
            ]
            patch_coefficients.extend(
                [(patch_pos_start + offset, -1.0), (patch_neg_start + offset, 1.0)]
            )
            add_constraint(patch_coefficients, 1.0 / folds, 1.0 / folds)

    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(len(constraint_lower), variable_count),
    ).tocsr()
    result = milp(
        objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, constraint_lower, constraint_upper),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        raise RuntimeError(f"balanced split solver found no feasible solution: {result.message}")

    group_fold_scores = result.x[:x_size].reshape(group_count, folds)
    group_folds = group_fold_scores.argmax(axis=1).astype(np.int8)
    if not np.allclose(group_fold_scores, np.rint(group_fold_scores), atol=1e-6) or not np.allclose(
        group_fold_scores.sum(axis=1), 1.0, atol=1e-6
    ):
        raise RuntimeError("balanced split solver returned a non-integral assignment")
    assignment = group_folds[inverse]
    sample_counts = np.bincount(assignment, minlength=folds)
    if sample_counts.min() < target_low or sample_counts.max() > target_high:
        raise RuntimeError("balanced split violates the sample-count constraints")
    for class_index in feasible_classes:
        present = {
            int(group_folds[group]) for group in np.flatnonzero(group_presence[:, class_index])
        }
        if len(present) != folds:
            raise RuntimeError("balanced split violates a feasible class-coverage constraint")

    metadata = {
        "optimizer": "scipy.optimize.milp (HiGHS)",
        "scipy_version": scipy_version,
        "time_limit_seconds": time_limit,
        "objective_weights": {
            "structurally_limited_class_fold_coverage": 100.0,
            "normalized_pixel_absolute_deviation": 1.0,
            "normalized_patch_absolute_deviation": 0.5,
        },
        "solver_status": int(result.status),
        "solver_success": bool(result.success),
        "solver_message": str(result.message),
        "solver_objective": float(result.fun),
        "solver_mip_gap": (
            float(result.mip_gap) if getattr(result, "mip_gap", None) is not None else None
        ),
        "groups": group_count,
        "active_classes": len(active_classes),
        "classes_constrained_to_all_folds": len(feasible_classes),
        "structurally_limited_classes": len(limited_classes),
        "fold_sample_counts": sample_counts.tolist(),
        "fold_group_counts": np.bincount(group_folds, minlength=folds).tolist(),
        "fold_group_count_bounds": [int(group_target_low), int(group_target_high)],
    }
    return assignment, metadata


def rebalance_group_split(
    hdf5_path: Path,
    labels_path: Path,
    source_split_path: Path,
    output: Path,
    *,
    folds: int = 5,
    time_limit: float = 300.0,
) -> dict[str, Any]:
    """Reassign a validated instance-component split using fine-class masks."""

    import h5py

    with np.load(source_split_path) as source:
        arrays = {name: np.asarray(source[name]) for name in source.files}
    sample_index = np.asarray(arrays["sample_index"], dtype=np.int64)
    components = np.asarray(arrays["component_id"], dtype=np.int64)
    if sample_index.ndim != 1 or components.shape != sample_index.shape:
        raise ValueError("source split has inconsistent sample/component vectors")

    gt_ids, fine_for_gt = selected_labels(labels_path)
    fine_names = sorted(set(fine_for_gt))
    fine_lookup = {name: index for index, name in enumerate(fine_names)}
    gt_lookup = {gt_id: fine_lookup[fine_name] for gt_id, fine_name in zip(gt_ids, fine_for_gt)}
    fine_counts = np.zeros((len(sample_index), len(fine_names)), dtype=np.int64)
    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as handle:
        dataset = handle["gt"]
        for start in range(0, len(sample_index), 256):
            stop = min(start + 256, len(sample_index))
            masks = np.asarray(dataset[sample_index[start:stop], ..., 0])
            for offset, mask in enumerate(masks):
                values, counts = np.unique(mask, return_counts=True)
                for value, count in zip(values, counts):
                    fine_index = gt_lookup.get(int(value))
                    if fine_index is not None:
                        fine_counts[start + offset, fine_index] += int(count)

    assignment, solver = assign_balanced_group_folds(
        fine_counts,
        components,
        folds=folds,
        time_limit=time_limit,
    )
    arrays["fold"] = assignment
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    result = {
        "hdf5": str(hdf5_path.resolve()),
        "labels": str(labels_path.resolve()),
        "source_split": str(source_split_path.resolve()),
        "source_split_sha256": hashlib.sha256(source_split_path.read_bytes()).hexdigest(),
        "output": str(output.resolve()),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "folds": folds,
        "fine_classes": fine_names,
        "solver": solver,
        "rotation": "test=fold k, validation=fold (k+1) mod 5, train=remaining folds",
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["metadata_sha256"] = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=300.0)
    args = parser.parse_args()
    result = rebalance_group_split(
        args.hdf5,
        args.labels,
        args.source_split,
        args.output,
        folds=args.folds,
        time_limit=args.time_limit,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
