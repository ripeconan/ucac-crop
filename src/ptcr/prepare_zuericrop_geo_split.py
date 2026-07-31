"""Derive an instance-purged version of the official contiguous strips.

Only patches containing an instance ID observed in more than one official
strip are removed.  The whole transitive component is deliberately *not*
discarded: that over-purge would retain only 2,291 patches instead of 26,876.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.split_zuericrop_groups import connected_components


def official_fold_assignment(samples: int) -> np.ndarray:
    if samples < 5:
        raise ValueError("at least five samples are required")
    assignment = np.empty(samples, dtype=np.int8)
    for fold in range(5):
        start = int(samples * fold * 0.2)
        stop = int(samples * (fold + 1) * 0.2)
        assignment[start:stop] = fold
    return assignment


def derive_patch_purged_split(
    instance_dataset: Any,
    *,
    expected_cross_ids: int | None = None,
    expected_purged_patches: int | None = None,
) -> dict[str, np.ndarray]:
    """Find cross-strip IDs, purge only their patches and rebuild components."""

    samples = int(instance_dataset.shape[0])
    folds = official_fold_assignment(samples)
    instance_rows: list[np.ndarray] = []
    owner: dict[int, int] = {}
    cross: set[int] = set()
    for index in range(samples):
        values = np.unique(np.asarray(instance_dataset[index, ..., 0], dtype=np.int64))
        values = values[values != 0]
        instance_rows.append(values)
        fold = int(folds[index])
        for identifier in values:
            previous = owner.setdefault(int(identifier), fold)
            if previous != fold:
                cross.add(int(identifier))
    if expected_cross_ids is not None and len(cross) != expected_cross_ids:
        raise ValueError(f"cross-strip instance count changed: {len(cross)}")
    purged_mask = np.asarray(
        [bool(cross.intersection(map(int, values))) for values in instance_rows], dtype=bool
    )
    if expected_purged_patches is not None and int(purged_mask.sum()) != expected_purged_patches:
        raise ValueError(f"purged patch count changed: {int(purged_mask.sum())}")
    sample_index = np.flatnonzero(~purged_mask)
    retained_rows = [instance_rows[int(index)] for index in sample_index]
    components = connected_components(retained_rows)
    retained_folds = folds[sample_index]
    for component in np.unique(components):
        if np.unique(retained_folds[components == component]).size != 1:
            raise RuntimeError("patch-level purge failed to remove cross-strip component overlap")
    return {
        "sample_index": sample_index.astype(np.int32),
        "fold": retained_folds,
        "component_id": components.astype(np.int32),
        "purged_sample_index": np.flatnonzero(purged_mask).astype(np.int32),
        "cross_fold_instance_id": np.asarray(sorted(cross), dtype=np.int32),
    }


def build_geo_split(
    hdf5_path: Path, output: Path, *, strict_official_asset: bool = True
) -> dict[str, Any]:
    import h5py

    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as handle:
        arrays = derive_patch_purged_split(
            handle["gt_instance"],
            expected_cross_ids=1_101 if strict_official_asset else None,
            expected_purged_patches=1_101 if strict_official_asset else None,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError("refusing to overwrite a geo-strip split")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, output)
    result = {
        "protocol": "geo_strip_purged_v3",
        "source": str(hdf5_path.resolve()),
        "output": str(output.resolve()),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "raw_samples": int(len(arrays["sample_index"]) + len(arrays["purged_sample_index"])),
        "retained_samples": len(arrays["sample_index"]),
        "purged_patches": len(arrays["purged_sample_index"]),
        "cross_fold_instance_ids": len(arrays["cross_fold_instance_id"]),
        "fold_counts": np.bincount(arrays["fold"], minlength=5).tolist(),
        "components": len(np.unique(arrays["component_id"])),
        "cross_fold_components": 0,
        "purge_rule": "remove only patches containing any cross-strip instance ID",
        "claim_status": "candidate pending independent audit",
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_geo_split(args.hdf5, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
