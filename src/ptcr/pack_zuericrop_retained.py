"""Build the immutable, retained-only ZueriCrop training pack.

The 41 GB upstream HDF5 is an unchunked array.  Random access to it over the
remote data mount is needlessly expensive, so the frozen protocol-v2 samples
are copied once, in increasing upstream-index order, to a local contiguous
HDF5.  The source is always opened read-only and publication is atomic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

FROZEN_SPLIT_SHA256 = "8ae67bfebe5430e4715741bcc8f0cf338f6fff8f8ce5685da7bfcceb97db25f6"
FROZEN_SOURCE_SHA256 = "738536d3a28154e9a47ab8431b325a0213e80e7b75e8df9f7f42cc815b322fde"
FROZEN_SOURCE_BYTES = 41_285_996_672
FROZEN_SAMPLES = 3_973
FROZEN_FOLD_COUNTS = (794, 795, 795, 794, 795)
FROZEN_COMPONENTS = 979
PACK_FILENAME = "zuericrop_crop_dense_v2_pilot.h5"
GEO_PACK_FILENAME = "zuericrop_geo_strip_purged_v3.h5"
METADATA_FILENAME = "metadata.json"
FROZEN_PROTOCOL_NAME = "crop_dense_v2_pilot"
GEO_PURGED_PROTOCOL_NAME = "geo_strip_purged_v3"
SUPPORTED_PROTOCOLS = (FROZEN_PROTOCOL_NAME, GEO_PURGED_PROTOCOL_NAME)
GEO_PURGED_SAMPLES = 26_876
GEO_PURGED_PATCHES = 1_101

TIER_COLUMNS = {
    "coarse": "2nd_tier",
    "middle": "3rd_tier",
    "fine": "4th_tier_ENG",
}


def sha256_file(path: Path, *, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    frozen = os.environ.get("PTCR_CODE_COMMIT", "").strip()
    if frozen:
        if len(frozen) != 40 or any(ch not in "0123456789abcdef" for ch in frozen.lower()):
            raise ValueError("PTCR_CODE_COMMIT must be a full 40-character Git SHA")
        return frozen.lower()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def hierarchy_mapping(labels_path: Path) -> dict[str, Any]:
    """Return compact deterministic mappings for the three modeled tiers."""

    with labels_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"GT", "1st_tier", *TIER_COLUMNS.values()}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("labels.csv is missing the ZueriCrop hierarchy columns")
    selected = [
        row
        for row in rows
        if row["1st_tier"].strip() == "Vegetation"
        and row[TIER_COLUMNS["fine"]].strip()
    ]
    if not selected:
        raise ValueError("labels.csv contains no modeled vegetation labels")
    raw_gt = np.asarray([int(row["GT"]) for row in selected], dtype=np.int32)
    if len(np.unique(raw_gt)) != len(raw_gt):
        raise ValueError("selected GT identifiers are not unique")

    names: dict[str, list[str]] = {}
    encoded: dict[str, np.ndarray] = {}
    for tier, column in TIER_COLUMNS.items():
        values = [row[column].strip() for row in selected]
        if any(not value for value in values):
            raise ValueError(f"selected labels contain an empty {column}")
        names[tier] = sorted(set(values))
        lookup = {name: index for index, name in enumerate(names[tier])}
        encoded[tier] = np.asarray([lookup[value] for value in values], dtype=np.int16)

    fine_to_middle = np.full(len(names["fine"]), -1, dtype=np.int16)
    fine_to_coarse = np.full(len(names["fine"]), -1, dtype=np.int16)
    middle_to_coarse = np.full(len(names["middle"]), -1, dtype=np.int16)
    for fine, middle, coarse in zip(
        encoded["fine"], encoded["middle"], encoded["coarse"], strict=True
    ):
        for mapping, child, parent, label in (
            (fine_to_middle, fine, middle, "fine-to-middle"),
            (fine_to_coarse, fine, coarse, "fine-to-coarse"),
            (middle_to_coarse, middle, coarse, "middle-to-coarse"),
        ):
            previous = int(mapping[int(child)])
            if previous >= 0 and previous != int(parent):
                raise ValueError(f"ZueriCrop hierarchy is not a tree at {label}")
            mapping[int(child)] = int(parent)
    if (fine_to_middle < 0).any() or (fine_to_coarse < 0).any():
        raise ValueError("some declared fine classes have no parent")

    return {
        "raw_gt": raw_gt,
        "coarse_index": encoded["coarse"],
        "middle_index": encoded["middle"],
        "fine_index": encoded["fine"],
        "coarse_names": names["coarse"],
        "middle_names": names["middle"],
        "fine_names": names["fine"],
        "fine_to_middle": fine_to_middle,
        "fine_to_coarse": fine_to_coarse,
        "middle_to_coarse": middle_to_coarse,
    }


def remap_mask(mask: np.ndarray, raw_gt: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Map raw semantic identifiers to compact classes; all other pixels are -1."""

    values = np.asarray(mask)
    output = np.full(values.shape, -1, dtype=np.int16)
    for raw, mapped in zip(raw_gt, target, strict=True):
        output[values == int(raw)] = int(mapped)
    return output


class InstanceLabelAudit:
    """Audit semantic/instance boundary mixtures and hard-check fold isolation."""

    def __init__(self) -> None:
        self.all_ids: set[int] = set()
        self.fine_counts_by_id: dict[int, Counter[int]] = {}
        self.fold_by_id: dict[int, int] = {}
        self.cross_fold: set[int] = set()

    def update(
        self, fine_target: np.ndarray, instance_mask: np.ndarray, *, fold: int | None = None
    ) -> None:
        target = np.asarray(fine_target)
        instances = np.asarray(instance_mask)
        if target.shape != instances.shape:
            raise ValueError("fine target and instance mask shapes disagree")
        identifiers = np.unique(instances)
        identifiers = identifiers[identifiers != 0]
        self.all_ids.update(map(int, identifiers))
        for identifier in identifiers:
            if fold is not None:
                previous_fold = self.fold_by_id.setdefault(int(identifier), int(fold))
                if previous_fold != int(fold):
                    self.cross_fold.add(int(identifier))
            labels, counts = np.unique(
                target[(instances == identifier) & (target >= 0)], return_counts=True
            )
            if len(labels):
                counter = self.fine_counts_by_id.setdefault(int(identifier), Counter())
                counter.update(
                    {int(label): int(count) for label, count in zip(labels, counts)}
                )

    def result(self) -> dict[str, Any]:
        modeled_ids = set(self.fine_counts_by_id)
        mixed_ids = sorted(
            identifier
            for identifier, counts in self.fine_counts_by_id.items()
            if len(counts) > 1
        )
        tie_ids = []
        dominance = []
        modeled_pixels = 0
        nonmajority_pixels = 0
        for identifier, counts in self.fine_counts_by_id.items():
            values = np.asarray(list(counts.values()), dtype=np.int64)
            total = int(values.sum())
            maximum = int(values.max())
            modeled_pixels += total
            nonmajority_pixels += total - maximum
            dominance.append(maximum / total)
            if int((values == maximum).sum()) > 1:
                tie_ids.append(identifier)
        dominance_array = np.asarray(dominance, dtype=np.float64)
        return {
            "nonzero_instance_ids": len(self.all_ids),
            "modeled_labeled_instance_ids": len(modeled_ids),
            "unmodeled_instance_ids": len(self.all_ids - modeled_ids),
            "mixed_fine_label_instance_ids": len(mixed_ids),
            "mixed_fine_label_instance_fraction": (
                len(mixed_ids) / len(modeled_ids) if modeled_ids else 0.0
            ),
            "mixed_fine_label_examples": mixed_ids[:20],
            "modeled_fine_pixels": modeled_pixels,
            "nonmajority_fine_pixels": nonmajority_pixels,
            "nonmajority_fine_pixel_fraction": (
                nonmajority_pixels / modeled_pixels if modeled_pixels else 0.0
            ),
            "global_majority_tie_instance_ids": len(tie_ids),
            "global_majority_tie_examples": sorted(tie_ids)[:20],
            "majority_dominance": {
                "min": float(dominance_array.min()) if len(dominance_array) else None,
                "p25": float(np.quantile(dominance_array, 0.25)) if len(dominance_array) else None,
                "median": float(np.median(dominance_array)) if len(dominance_array) else None,
                "p75": float(np.quantile(dominance_array, 0.75)) if len(dominance_array) else None,
                "max": float(dominance_array.max()) if len(dominance_array) else None,
            },
            "cross_fold_instance_ids": len(self.cross_fold),
            "cross_fold_examples": sorted(self.cross_fold)[:20],
            "pixel_target_rule": "retain original per-pixel semantic gt",
            "instance_metric_rule": (
                "aggregate all fold pixels per instance; use global majority fine truth; "
                "exclude and report target-majority ties"
            ),
            "interpretation": "semantic/instance boundary mixture, not a patch-label target",
            "status": "PASS" if not self.cross_fold else "FAIL",
        }


def pack_filename(protocol_name: str) -> str:
    if protocol_name == FROZEN_PROTOCOL_NAME:
        return PACK_FILENAME
    if protocol_name == GEO_PURGED_PROTOCOL_NAME:
        return GEO_PACK_FILENAME
    return f"zuericrop_{protocol_name}.h5"


def validate_split(
    arrays: dict[str, np.ndarray], *, require_frozen_protocol: bool = True,
    protocol_name: str = FROZEN_PROTOCOL_NAME,
) -> dict[str, Any]:
    required = {"sample_index", "fold", "component_id"}
    missing = sorted(required - arrays.keys())
    if missing:
        raise ValueError(f"split artifact is missing arrays: {missing}")
    sample_index = np.asarray(arrays["sample_index"], dtype=np.int64)
    folds = np.asarray(arrays["fold"], dtype=np.int64)
    components = np.asarray(arrays["component_id"], dtype=np.int64)
    if sample_index.ndim != 1 or folds.shape != sample_index.shape or components.shape != sample_index.shape:
        raise ValueError("split sample/fold/component arrays must be matching vectors")
    if len(sample_index) == 0 or len(np.unique(sample_index)) != len(sample_index):
        raise ValueError("split sample indices must be non-empty and unique")
    if (np.diff(sample_index) <= 0).any():
        raise ValueError("split sample indices must be strictly increasing")
    if (folds < 0).any() or (folds >= 5).any():
        raise ValueError("split folds must be in [0, 4]")
    crossing = 0
    for component in np.unique(components):
        crossing += int(np.unique(folds[components == component]).size != 1)
    result = {
        "samples": len(sample_index),
        "fold_counts": np.bincount(folds, minlength=5).tolist(),
        "components": len(np.unique(components)),
        "cross_fold_components": int(crossing),
    }
    if crossing:
        raise ValueError("split contains connected components crossing folds")
    if require_frozen_protocol and protocol_name == FROZEN_PROTOCOL_NAME:
        expected = {
            "samples": FROZEN_SAMPLES,
            "fold_counts": list(FROZEN_FOLD_COUNTS),
            "components": FROZEN_COMPONENTS,
            "cross_fold_components": 0,
        }
        if result != expected:
            raise ValueError(f"split does not match frozen v2 structure: {result} != {expected}")
    elif require_frozen_protocol and protocol_name == GEO_PURGED_PROTOCOL_NAME:
        if result["samples"] != GEO_PURGED_SAMPLES:
            raise ValueError("geo-strip v3 must retain exactly 26,876 patches")
        if len(arrays.get("purged_sample_index", ())) != GEO_PURGED_PATCHES:
            raise ValueError("geo-strip v3 must record exactly 1,101 purged patches")
        if len(arrays.get("cross_fold_instance_id", ())) != 1_101:
            raise ValueError("geo-strip v3 must record exactly 1,101 cross-strip IDs")
        boundaries = np.asarray([0, 5595, 11190, 16786, 22381, 27977])
        expected_folds = np.searchsorted(boundaries[1:], sample_index, side="right")
        if not np.array_equal(folds, expected_folds):
            raise ValueError("geo-strip v3 folds do not follow official contiguous boundaries")
        purged = np.asarray(arrays["purged_sample_index"], dtype=np.int64)
        if len(np.unique(purged)) != len(purged) or np.intersect1d(purged, sample_index).size:
            raise ValueError("geo-strip v3 retained and purged sample indices are inconsistent")
        if len(sample_index) + len(purged) != 27_977:
            raise ValueError("geo-strip v3 retained and purged rows do not cover the source")
    elif require_frozen_protocol:
        raise ValueError(f"unsupported strict ZueriCrop protocol: {protocol_name}")
    return result


def _write_string_dataset(group: Any, name: str, values: list[str]) -> None:
    import h5py

    group.create_dataset(name, data=np.asarray(values, dtype=h5py.string_dtype("utf-8")))


def build_retained_pack(
    hdf5_path: Path,
    labels_path: Path,
    split_path: Path,
    output_dir: Path,
    *,
    batch_size: int = 16,
    require_frozen_protocol: bool = True,
    verify_source_hash: bool = False,
    protocol_name: str = FROZEN_PROTOCOL_NAME,
    code_commit: str | None = None,
) -> dict[str, Any]:
    """Copy the frozen rows to a local HDF5 and write verified provenance."""

    import h5py

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not hdf5_path.is_file() or not labels_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("source HDF5, labels and split must all exist")
    split_sha = sha256_file(split_path)
    if (
        require_frozen_protocol
        and protocol_name == FROZEN_PROTOCOL_NAME
        and split_sha != FROZEN_SPLIT_SHA256
    ):
        raise ValueError(f"refusing non-frozen split SHA-256: {split_sha}")
    if require_frozen_protocol and hdf5_path.stat().st_size != FROZEN_SOURCE_BYTES:
        raise ValueError("source HDF5 byte size differs from the frozen artifact")
    if not protocol_name.strip() or (
        require_frozen_protocol and protocol_name not in SUPPORTED_PROTOCOLS
    ):
        raise ValueError(f"unsupported protocol_name: {protocol_name}")
    resolved_code_commit = code_commit.strip().lower() if code_commit else git_commit()
    if len(resolved_code_commit) != 40 or any(
        character not in "0123456789abcdef" for character in resolved_code_commit
    ):
        if require_frozen_protocol:
            raise ValueError("formal pack requires a full --code-commit or PTCR_CODE_COMMIT")
        resolved_code_commit = "unknown"
    packer_sha = sha256_file(Path(__file__))
    source_sha = FROZEN_SOURCE_SHA256 if require_frozen_protocol else "not_recomputed"
    if verify_source_hash:
        source_sha = sha256_file(hdf5_path)
        if require_frozen_protocol and source_sha != FROZEN_SOURCE_SHA256:
            raise ValueError("source HDF5 SHA-256 differs from the frozen artifact")

    with np.load(split_path, allow_pickle=False) as split_handle:
        arrays = {name: np.asarray(split_handle[name]) for name in split_handle.files}
    split_audit = validate_split(
        arrays,
        require_frozen_protocol=require_frozen_protocol,
        protocol_name=protocol_name,
    )
    sample_index = np.asarray(arrays["sample_index"], dtype=np.int64)
    folds = np.asarray(arrays["fold"], dtype=np.int8)
    hierarchy = hierarchy_mapping(labels_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / pack_filename(protocol_name)
    metadata_path = output_dir / METADATA_FILENAME
    success_path = output_dir / "_SUCCESS"
    temporary = output_dir / f".{PACK_FILENAME}.tmp"
    for protected in (output_path, metadata_path, success_path, temporary):
        if protected.exists():
            raise FileExistsError(f"refusing to overwrite existing pack artifact: {protected}")

    started = time.time()
    try:
        with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as source:
            for name in ("data", "gt", "gt_instance"):
                if name not in source:
                    raise ValueError(f"source HDF5 is missing {name}")
            if sample_index[-1] >= source["data"].shape[0]:
                raise ValueError("split sample index points outside source HDF5")
            if source["data"].shape[2:4] != source["gt"].shape[1:3]:
                raise ValueError("source image and semantic-mask shapes disagree")
            geo_source_audit: dict[str, Any] | None = None
            if require_frozen_protocol and protocol_name == GEO_PURGED_PROTOCOL_NAME:
                from ptcr.prepare_zuericrop_geo_split import derive_patch_purged_split

                independently_derived = derive_patch_purged_split(
                    source["gt_instance"],
                    expected_cross_ids=1_101,
                    expected_purged_patches=1_101,
                )
                for key in (
                    "sample_index",
                    "fold",
                    "component_id",
                    "purged_sample_index",
                    "cross_fold_instance_id",
                ):
                    if not np.array_equal(np.asarray(arrays[key]), independently_derived[key]):
                        raise ValueError(f"geo-strip v3 split fails source audit at {key}")
                geo_source_audit = {
                    "status": "PASS",
                    "retained_samples": len(independently_derived["sample_index"]),
                    "purged_patches": len(independently_derived["purged_sample_index"]),
                    "cross_fold_instance_ids": len(
                        independently_derived["cross_fold_instance_id"]
                    ),
                    "retained_cross_fold_components": 0,
                }

            with h5py.File(temporary, "w", libver="latest") as target:
                target.attrs["schema_version"] = 1
                target.attrs["dataset"] = "ZueriCrop"
                target.attrs["protocol"] = protocol_name
                population = (
                    "foreground_ge_0.9_crop_dense"
                    if protocol_name == FROZEN_PROTOCOL_NAME
                    else "official_t0_population_minus_cross_strip_instance_patches"
                    if protocol_name == GEO_PURGED_PROTOCOL_NAME
                    else "declared_by_split"
                )
                target.attrs["population"] = population
                target.attrs["geographic_split_claim"] = (
                    "candidate_pending_independent_audit"
                    if protocol_name == GEO_PURGED_PROTOCOL_NAME
                    else "false"
                )
                target.attrs["source_sha256"] = source_sha
                target.attrs["split_sha256"] = split_sha
                target.attrs["labels_sha256"] = sha256_file(labels_path)
                target.attrs["created_utc"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                )
                target.attrs["code_commit"] = resolved_code_commit
                target.attrs["packer_sha256"] = packer_sha

                data_shape = (len(sample_index), *source["data"].shape[1:])
                gt_shape = (len(sample_index), *source["gt"].shape[1:])
                packed_data = target.create_dataset("data", shape=data_shape, dtype=source["data"].dtype)
                packed_gt = target.create_dataset("gt", shape=gt_shape, dtype=source["gt"].dtype)
                packed_instance = target.create_dataset(
                    "gt_instance", shape=gt_shape, dtype=source["gt_instance"].dtype
                )
                target.create_dataset("sample_index", data=sample_index.astype(np.int32))
                target.create_dataset("fold", data=folds)
                target.create_dataset(
                    "component_id", data=np.asarray(arrays["component_id"], dtype=np.int32)
                )
                for optional in ("dominant_gt", "foreground_fraction"):
                    if optional in arrays:
                        target.create_dataset(optional, data=arrays[optional])

                hierarchy_group = target.create_group("hierarchy")
                for name in (
                    "raw_gt",
                    "coarse_index",
                    "middle_index",
                    "fine_index",
                    "fine_to_middle",
                    "fine_to_coarse",
                    "middle_to_coarse",
                ):
                    hierarchy_group.create_dataset(name, data=hierarchy[name])
                for name in ("coarse_names", "middle_names", "fine_names"):
                    _write_string_dataset(hierarchy_group, name, hierarchy[name])

                support = {
                    tier: np.zeros((5, len(hierarchy[f"{tier}_names"])), dtype=np.int64)
                    for tier in ("coarse", "middle", "fine")
                }
                instance_label_audit = InstanceLabelAudit()
                for start in range(0, len(sample_index), batch_size):
                    stop = min(start + batch_size, len(sample_index))
                    selected = sample_index[start:stop]
                    images = np.asarray(source["data"][selected])
                    masks = np.asarray(source["gt"][selected])
                    instances = np.asarray(source["gt_instance"][selected])
                    packed_data[start:stop] = images
                    packed_gt[start:stop] = masks
                    packed_instance[start:stop] = instances
                    semantic = masks[..., 0]
                    for row, fold in enumerate(folds[start:stop]):
                        fine_target: np.ndarray | None = None
                        for tier in ("coarse", "middle", "fine"):
                            remapped = remap_mask(
                                semantic[row], hierarchy["raw_gt"], hierarchy[f"{tier}_index"]
                            )
                            if tier == "fine":
                                fine_target = remapped
                            valid = remapped >= 0
                            support[tier][int(fold)] += np.bincount(
                                remapped[valid], minlength=support[tier].shape[1]
                            )
                        assert fine_target is not None
                        instance_label_audit.update(
                            fine_target, instances[row, ..., 0], fold=int(fold)
                        )
                instance_audit_result = instance_label_audit.result()
                if instance_audit_result["status"] != "PASS":
                    raise ValueError(
                        "gt_instance crosses frozen folds: "
                        f"{instance_audit_result['cross_fold_examples']}"
                    )
                target.attrs["instance_semantic_boundary_audit"] = json.dumps(
                    instance_audit_result, sort_keys=True
                )
                support_group = target.create_group("support")
                for tier, counts in support.items():
                    support_group.create_dataset(f"{tier}_pixels_by_fold", data=counts)
                target.flush()
        os.replace(temporary, output_path)
    except BaseException:  # noqa: TRY203
        # A .tmp is intentionally retained after failure: its presence prevents
        # an accidental resume from treating a partial pack as complete.
        raise

    output_sha = sha256_file(output_path)
    metadata = {
        "schema_version": 1,
        "dataset": "ZueriCrop",
        "protocol": protocol_name,
        "population": (
            "foreground_ge_0.9_crop_dense"
            if protocol_name == FROZEN_PROTOCOL_NAME
            else "official_t0_population_minus_cross_strip_instance_patches"
            if protocol_name == GEO_PURGED_PROTOCOL_NAME
            else "declared_by_split"
        ),
        "claim_scope": (
            "crop-dense component-safe pilot; not official t=0 or geographic-fold reproduction"
            if protocol_name == FROZEN_PROTOCOL_NAME
            else "purged official contiguous-strip candidate; geographic claim pending independent audit"
            if protocol_name == GEO_PURGED_PROTOCOL_NAME
            else "custom engineering protocol"
        ),
        "pack": str(output_path.resolve()),
        "pack_bytes": output_path.stat().st_size,
        "pack_sha256": output_sha,
        "source": str(hdf5_path.resolve()),
        "source_bytes": hdf5_path.stat().st_size,
        "source_sha256": source_sha,
        "source_hash_recomputed": bool(verify_source_hash),
        "labels": str(labels_path.resolve()),
        "labels_sha256": sha256_file(labels_path),
        "split": str(split_path.resolve()),
        "split_sha256": split_sha,
        "split_audit": split_audit,
        "instance_semantic_boundary_audit": instance_audit_result,
        "geo_source_audit": geo_source_audit,
        "class_counts": {
            tier: len(hierarchy[f"{tier}_names"])
            for tier in ("coarse", "middle", "fine")
        },
        "copy_batch_size": batch_size,
        "elapsed_seconds": time.time() - started,
        "code_commit": resolved_code_commit,
        "packer_sha256": packer_sha,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    success = {
        "pack_sha256": output_sha,
        "metadata_sha256": sha256_file(metadata_path),
        "samples": split_audit["samples"],
        "code_commit": resolved_code_commit,
        "packer_sha256": packer_sha,
    }
    success_path.write_text(json.dumps(success, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--hdf5", type=Path, required=True)
    argument_parser.add_argument("--labels", type=Path, required=True)
    argument_parser.add_argument("--split", type=Path, required=True)
    argument_parser.add_argument("--output-dir", type=Path, required=True)
    argument_parser.add_argument("--batch-size", type=int, default=16)
    argument_parser.add_argument("--verify-source-hash", action="store_true")
    argument_parser.add_argument(
        "--protocol-name", choices=SUPPORTED_PROTOCOLS, default=FROZEN_PROTOCOL_NAME
    )
    argument_parser.add_argument(
        "--allow-nonfrozen-protocol",
        action="store_true",
        help="engineering-only support for a separately frozen full-population/purged split",
    )
    argument_parser.add_argument("--code-commit", default=os.environ.get("PTCR_CODE_COMMIT"))
    return argument_parser


def main() -> None:
    args = parser().parse_args()
    result = build_retained_pack(
        args.hdf5,
        args.labels,
        args.split,
        args.output_dir,
        batch_size=args.batch_size,
        require_frozen_protocol=not args.allow_nonfrozen_protocol,
        verify_source_hash=args.verify_source_hash,
        protocol_name=args.protocol_name,
        code_commit=args.code_commit,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
