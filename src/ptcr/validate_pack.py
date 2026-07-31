"""Validate the packed Stage 0 arrays against the original ZIP."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(args.packed_root / "data.npy", mmap_mode="r")
    dates = np.load(args.packed_root / "dates.npy", mmap_mode="r")
    centers = np.load(args.packed_root / "centers.npy", mmap_mode="r")
    lengths = np.load(args.packed_root / "lengths.npy", mmap_mode="r")
    with (args.packed_root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    count = len(manifest)
    if not (
        data.shape[0] == dates.shape[0] == centers.shape[0] == lengths.shape[0] == count
    ):
        raise ValueError("Packed array and manifest row counts disagree")
    if int(lengths.min()) < 1 or int(lengths.max()) > data.shape[1]:
        raise ValueError(f"Invalid lengths range: {lengths.min()}..{lengths.max()}")

    generator = random.Random(args.seed)
    indices = generator.sample(range(count), min(args.samples, count))
    with zipfile.ZipFile(args.archive) as archive:
        member_by_name = {
            name.rsplit("/", maxsplit=1)[-1]: name
            for name in archive.namelist()
            if name.endswith(".npz")
        }
        for index in indices:
            row = manifest[index]
            if int(row["row"]) != index:
                raise ValueError(f"Manifest row mismatch at {index}")
            filename = row["filename"]
            with archive.open(member_by_name[filename]) as handle, np.load(
                io.BytesIO(handle.read()), allow_pickle=False
            ) as original:
                original_data = original["data"].astype(np.float32) * 1e-4
                original_dates = original["dates"].astype("datetime64[D]")
                original_doy = (
                    original_dates - original_dates.astype("datetime64[Y]")
                ).astype(np.int16)
                original_center = original["center"].astype(np.float32).reshape(-1)
            length = int(lengths[index])
            if length != len(original_data):
                raise ValueError(f"Length mismatch for {filename}")
            if not np.allclose(data[index, :length].astype(np.float32), original_data, atol=5e-4):
                raise ValueError(f"Reflectance mismatch for {filename}")
            if not np.array_equal(dates[index, :length], original_doy):
                raise ValueError(f"Date mismatch for {filename}")
            if not np.allclose(centers[index], original_center):
                raise ValueError(f"Center mismatch for {filename}")

    summary = {
        "status": "ok",
        "rows": count,
        "data_shape": list(data.shape),
        "length_min": int(lengths.min()),
        "length_max": int(lengths.max()),
        "length_mean": float(lengths.mean()),
        "checked_against_archive": len(indices),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
