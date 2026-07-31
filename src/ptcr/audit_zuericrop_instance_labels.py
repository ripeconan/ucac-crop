"""Quantify semantic-boundary mixtures within ZueriCrop field instances."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.pack_zuericrop_retained import (
    InstanceLabelAudit,
    hierarchy_mapping,
    remap_mask,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def audit_instance_label_mixture(
    hdf5_path: Path,
    labels_path: Path,
    split_path: Path,
) -> dict[str, Any]:
    """Audit mixtures without changing pixel targets or deleting patches."""

    import h5py

    with np.load(split_path, allow_pickle=False) as split:
        sample_index = np.asarray(split["sample_index"], dtype=np.int64)
        folds = np.asarray(split["fold"], dtype=np.int8)
    hierarchy = hierarchy_mapping(labels_path)
    audit = InstanceLabelAudit()
    patches_by_id: dict[int, set[int]] = defaultdict(set)
    within_patch_mixed: set[int] = set()
    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as handle:
        for position, source_index in enumerate(sample_index):
            raw = np.asarray(handle["gt"][int(source_index), ..., 0])
            instances = np.asarray(handle["gt_instance"][int(source_index), ..., 0])
            fine = remap_mask(raw, hierarchy["raw_gt"], hierarchy["fine_index"])
            audit.update(fine, instances, fold=int(folds[position]))
            for identifier in np.unique(instances):
                if int(identifier) == 0:
                    continue
                labels = np.unique(fine[(instances == identifier) & (fine >= 0)])
                if len(labels):
                    patches_by_id[int(identifier)].add(int(source_index))
                if len(labels) > 1:
                    within_patch_mixed.add(int(identifier))

    summary = audit.result()
    mixed_ids = sorted(
        identifier
        for identifier, counts in audit.fine_counts_by_id.items()
        if len(counts) > 1
    )
    tie_ids = sorted(
        identifier
        for identifier, counts in audit.fine_counts_by_id.items()
        if sum(value == max(counts.values()) for value in counts.values()) > 1
    )
    affected_patches = sorted(
        set().union(*(patches_by_id[identifier] for identifier in mixed_ids))
        if mixed_ids
        else set()
    )
    position_for_source = {int(source): position for position, source in enumerate(sample_index)}
    affected_positions = np.asarray(
        [position_for_source[source] for source in affected_patches], dtype=np.int64
    )
    affected_fold_counts = (
        np.bincount(folds[affected_positions], minlength=5).tolist()
        if len(affected_positions)
        else [0] * 5
    )
    details = []
    fine_names = hierarchy["fine_names"]
    for identifier in mixed_ids[:100]:
        counts = audit.fine_counts_by_id[identifier]
        total = sum(counts.values())
        maximum = max(counts.values())
        details.append(
            {
                "instance_id": identifier,
                "source_patches": sorted(patches_by_id[identifier]),
                "fine_pixel_counts": {
                    fine_names[label]: count for label, count in sorted(counts.items())
                },
                "majority_dominance": maximum / total,
                "global_majority_tie": identifier in tie_ids,
                "mixed_within_at_least_one_patch": identifier in within_patch_mixed,
            }
        )
    return {
        "schema_version": 2,
        "hdf5": str(hdf5_path.resolve()),
        "labels": str(labels_path.resolve()),
        "split": str(split_path.resolve()),
        "split_sha256": _sha256(split_path),
        **summary,
        "mixed_fine_label_instance_id_list": mixed_ids,
        "global_majority_tie_instance_id_list": tie_ids,
        "affected_source_patch_count": len(affected_patches),
        "affected_source_patch_fraction": len(affected_patches) / len(sample_index),
        "affected_source_patch_fold_counts": affected_fold_counts,
        "mixed_within_patch_instance_count": len(within_patch_mixed & set(mixed_ids)),
        "mixed_cross_patch_only_instance_count": len(set(mixed_ids) - within_patch_mixed),
        "detail_examples": details,
        "diagnosis": (
            "semantic gt and gt_instance raster boundaries are not pixel-identical; "
            "this is a metric aggregation issue, not a patch-label target failure"
        ),
        "frozen_handling": {
            "training_and_pixel_metrics": "retain original per-pixel semantic gt",
            "instance_truth": "global fold-wide pixel majority for each gt_instance",
            "target_majority_ties": "exclude from all hierarchy-level instance metrics and report",
            "cross_fold_instances": "hard failure",
            "patch_purge": "forbidden because it would discard most crop-dense patches",
            "silent_majority_relabeling": "forbidden; majority is used only for reported instance metrics",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_instance_label_mixture(args.hdf5, args.labels, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "status",
        "mixed_fine_label_instance_ids",
        "mixed_fine_label_instance_fraction",
        "affected_source_patch_count",
        "nonmajority_fine_pixel_fraction",
        "global_majority_tie_instance_ids",
        "cross_fold_instance_ids",
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
