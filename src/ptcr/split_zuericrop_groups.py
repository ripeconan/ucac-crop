"""Build deterministic instance-connected folds for retained ZueriCrop patches."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

OFFICIAL_FOREGROUND_THRESHOLD = 0.9


def connected_components(instance_rows: Iterable[Iterable[int]]) -> np.ndarray:
    """Return compact component IDs for rows sharing any non-zero instance."""

    rows = [tuple(int(value) for value in values if int(value) != 0) for values in instance_rows]
    parent = np.arange(len(rows), dtype=np.int32)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[int(parent[index])]
            index = int(parent[index])
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    owner: dict[int, int] = {}
    for row, identifiers in enumerate(rows):
        for identifier in identifiers:
            previous = owner.setdefault(identifier, row)
            union(row, previous)
    roots = np.asarray([find(index) for index in range(len(rows))])
    _, compact = np.unique(roots, return_inverse=True)
    return compact.astype(np.int32)


def assign_group_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Stratify dominant semantic labels without breaking a component."""

    targets = np.asarray(labels)
    components = np.asarray(groups)
    if targets.ndim != 1 or targets.shape != components.shape or len(targets) < folds:
        raise ValueError("labels/groups must be matching vectors with at least one row per fold")
    if folds < 2 or len(np.unique(components)) < folds:
        raise ValueError("at least one connected group is required per fold")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignment = np.full(len(targets), -1, dtype=np.int8)
    for fold, (_, test) in enumerate(
        splitter.split(np.zeros((len(targets), 1)), targets, components)
    ):
        assignment[test] = fold
    if (assignment < 0).any():
        raise RuntimeError("some retained samples were not assigned to a fold")
    for group in np.unique(components):
        if len(np.unique(assignment[components == group])) != 1:
            raise RuntimeError("a connected instance group crosses derived folds")
    return assignment


def _dominant_nonzero(mask: np.ndarray) -> int:
    values, counts = np.unique(mask[mask != 0], return_counts=True)
    return int(values[counts.argmax()]) if len(values) else 0


def build_group_split(
    hdf5_path: Path,
    output: Path,
    *,
    folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Scan semantic/instance masks and persist a group-safe fold artifact."""

    import h5py

    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as handle:
        samples = int(handle["gt"].shape[0])
        foreground = np.empty(samples, dtype=np.float32)
        dominant = np.zeros(samples, dtype=np.int32)
        for start in range(0, samples, 256):
            stop = min(start + 256, samples)
            masks = np.asarray(handle["gt"][start:stop, ..., 0])
            foreground[start:stop] = np.count_nonzero(masks, axis=(1, 2)) / (
                masks.shape[1] * masks.shape[2]
            )
            for offset, mask in enumerate(masks):
                dominant[start + offset] = _dominant_nonzero(mask)
        sample_index = np.flatnonzero(foreground >= OFFICIAL_FOREGROUND_THRESHOLD)
        instance_rows: list[np.ndarray] = []
        for index in sample_index:
            identifiers = np.unique(np.asarray(handle["gt_instance"][int(index), ..., 0]))
            instance_rows.append(identifiers[identifiers != 0])

    components = connected_components(instance_rows)
    assignment = assign_group_folds(
        dominant[sample_index], components, folds=folds, seed=seed
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        sample_index=sample_index.astype(np.int32),
        fold=assignment,
        component_id=components,
        dominant_gt=dominant[sample_index],
        foreground_fraction=foreground[sample_index],
    )
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    component_sizes = np.bincount(components)
    result: dict[str, Any] = {
        "hdf5": str(hdf5_path.resolve()),
        "output": str(output.resolve()),
        "output_sha256": digest,
        "seed": seed,
        "folds": folds,
        "foreground_threshold": OFFICIAL_FOREGROUND_THRESHOLD,
        "raw_samples": samples,
        "retained_samples": len(sample_index),
        "connected_components": len(component_sizes),
        "largest_component_samples": int(component_sizes.max()),
        "multi_sample_components": int((component_sizes > 1).sum()),
        "fold_sample_counts": {
            str(fold + 1): int((assignment == fold).sum()) for fold in range(folds)
        },
        "fold_component_counts": {
            str(fold + 1): len(np.unique(components[assignment == fold]))
            for fold in range(folds)
        },
        "cross_fold_components": 0,
        "rotation": "test=fold k, validation=fold (k+1) mod 5, train=remaining folds",
    }
    metadata = output.with_suffix(".json")
    metadata.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = build_group_split(
        args.hdf5, args.output, folds=args.folds, seed=args.seed
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
