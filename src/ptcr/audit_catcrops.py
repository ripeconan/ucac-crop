"""Audit the public CatCrops HDF5 release and its temporal transfer protocol."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _hdf5_key(path: str) -> str:
    return path.lstrip("/")


def _audit_partition(
    root: Path, year: int, region: str, scan_values: bool
) -> tuple[dict[str, Any], dict[int, tuple[int, int]]]:
    import h5py

    index_path = root / str(year) / "L2A" / f"{region}.csv"
    hdf5_path = root / str(year) / "L2A" / f"{region}.h5"
    rows = _read_rows(index_path)
    ids = [int(row["id"]) for row in rows]
    lengths = np.asarray([int(row["sequencelength"]) for row in rows])
    class_ids = np.asarray([int(row["classid"]) for row in rows])
    classes = Counter(row["classname"] for row in rows)
    parcel_labels = {
        int(row["id"]): (int(row["classid"]), int(row["CODE_CULTU"])) for row in rows
    }
    missing = 0
    shape_mismatch = 0
    nonfinite = 0
    nonmonotone_dates = 0
    total_observations = 0
    date_min: float | None = None
    date_max: float | None = None
    feature_min = np.full(11, np.inf, dtype=np.float64)
    feature_max = np.full(11, -np.inf, dtype=np.float64)
    hdf5_datasets = 0
    with h5py.File(hdf5_path, "r") as handle:
        # A full value scan already opens every indexed dataset. Avoid a second
        # recursive HDF5 traversal in that mode: it doubles metadata pressure on
        # the FUSE-backed archive and has no additional validation value.
        if not scan_values:
            def count_dataset(_name: str, value: Any) -> None:
                nonlocal hdf5_datasets
                if isinstance(value, h5py.Dataset):
                    hdf5_datasets += 1

            handle.visititems(count_dataset)
        for row in rows:
            key = _hdf5_key(row["path"])
            if key not in handle:
                missing += 1
                continue
            dataset = handle[key]
            expected = int(row["sequencelength"])
            if dataset.ndim != 2 or dataset.shape != (expected, 12):
                shape_mismatch += 1
            total_observations += int(dataset.shape[0])
            if not scan_values:
                continue
            values = np.asarray(dataset)
            if not np.isfinite(values).all():
                nonfinite += 1
            dates = values[:, 0]
            if len(dates) > 1 and np.any(np.diff(dates) < 0):
                nonmonotone_dates += 1
            if len(dates):
                current_min = float(dates.min())
                current_max = float(dates.max())
                date_min = current_min if date_min is None else min(date_min, current_min)
                date_max = current_max if date_max is None else max(date_max, current_max)
                feature_min = np.minimum(feature_min, values[:, 1:].min(axis=0))
                feature_max = np.maximum(feature_max, values[:, 1:].max(axis=0))
    result: dict[str, Any] = {
        "year": year,
        "region": region,
        "samples": len(rows),
        "unique_parcels": len(set(ids)),
        "duplicate_parcel_rows": len(ids) - len(set(ids)),
        "classes": len(classes),
        "class_ids": sorted(set(class_ids.tolist())),
        "class_counts": dict(classes.most_common()),
        "sequence_length": {
            "min": int(lengths.min()),
            "median": float(np.median(lengths)),
            "max": int(lengths.max()),
        },
        "total_observations": total_observations,
        "hdf5_datasets": hdf5_datasets if not scan_values else len(rows) - missing,
        "missing_hdf5_keys": missing,
        "shape_mismatches": shape_mismatch,
        "scan_values": scan_values,
    }
    if scan_values:
        result["nonfinite_datasets"] = nonfinite
        result["nonmonotone_date_datasets"] = nonmonotone_dates
        result["date_ns_min"] = date_min
        result["date_ns_max"] = date_max
        result["feature_min"] = feature_min.tolist()
        result["feature_max"] = feature_max.tolist()
    return result, parcel_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scan-values", action="store_true")
    args = parser.parse_args()

    partitions: list[dict[str, Any]] = []
    labels: dict[tuple[int, str], dict[int, tuple[int, int]]] = {}
    for year in (2022, 2023):
        for region in ("baixter", "lleida"):
            audit, parcel_labels = _audit_partition(
                args.root, year, region, args.scan_values
            )
            partitions.append(audit)
            labels[(year, region)] = parcel_labels
            print(json.dumps(audit), flush=True)

    transfer: dict[str, Any] = {}
    for region in ("baixter", "lleida"):
        source = labels[(2022, region)]
        target = labels[(2023, region)]
        shared = sorted(set(source) & set(target))
        same_class = sum(source[parcel][0] == target[parcel][0] for parcel in shared)
        transfer[region] = {
            "source_samples": len(source),
            "target_samples": len(target),
            "shared_parcel_ids": len(shared),
            "shared_same_class": same_class,
            "shared_changed_class": len(shared) - same_class,
        }

    result = {
        "root": str(args.root),
        "partitions": partitions,
        "temporal_transfer_2022_to_2023": transfer,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
