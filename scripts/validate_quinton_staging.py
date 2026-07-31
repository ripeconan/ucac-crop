#!/usr/bin/env python3
"""Validate the extracted Quinton/Deep Crop Rotation dataset layout."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="directory containing data_pse")
    parser.add_argument("--expected-per-year", type=int, default=103_602)
    args = parser.parse_args()

    data_root = args.root / "data_pse"
    year_paths: dict[str, list[Path]] = {}
    year_ids: dict[str, set[str]] = {}
    for year in ("2018", "2019", "2020"):
        paths = sorted((data_root / "DATA" / year).glob("*.npy"))
        if len(paths) != args.expected_per_year:
            raise ValueError(
                f"{year}: expected {args.expected_per_year} files, found {len(paths)}"
            )
        year_paths[year] = paths
        year_ids[year] = {path.stem for path in paths}

    reference_ids = year_ids["2018"]
    for year in ("2019", "2020"):
        if year_ids[year] != reference_ids:
            missing = len(reference_ids - year_ids[year])
            extra = len(year_ids[year] - reference_ids)
            raise ValueError(f"{year}: parcel IDs differ (missing={missing}, extra={extra})")

    metadata = {}
    for name in ("labels.json", "dates.json", "geomfeat.json"):
        path = data_root / "META" / name
        with path.open("r", encoding="utf-8") as handle:
            metadata[name] = json.load(handle)

    norm_path = data_root / "normvals_tot.pkl"
    with norm_path.open("rb") as handle:
        norm_values = pickle.load(handle)

    samples = []
    for year, paths in year_paths.items():
        for index in (0, len(paths) // 2, len(paths) - 1):
            path = paths[index]
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.size == 0:
                raise ValueError(f"empty array: {path}")
            samples.append(
                {
                    "year": year,
                    "file": path.name,
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                }
            )

    print(
        json.dumps(
            {
                "files_per_year": {
                    year: len(paths) for year, paths in year_paths.items()
                },
                "shared_parcel_ids": len(reference_ids),
                "metadata_types": {
                    name: type(value).__name__ for name, value in metadata.items()
                },
                "norm_type": type(norm_values).__name__,
                "sample_arrays": samples,
                "verdict": "PASS",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
