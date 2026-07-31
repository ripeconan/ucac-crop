"""Pack CatCrops HDF5 parcels into contiguous arrays for stable GPU training."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

PARTITIONS = ((2022, "baixter"), (2022, "lleida"), (2023, "baixter"), (2023, "lleida"))
PADDING_DAY = np.iinfo(np.int16).min
FEATURES = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "CP")


def _relative_days(values: np.ndarray, year: int) -> np.ndarray:
    days = values.astype("datetime64[ns]").astype("datetime64[D]")
    relative = (days - np.datetime64(f"{year}-01-01")).astype(np.int64)
    if len(relative) and (relative.min() < -800 or relative.max() > 400):
        raise ValueError(f"unexpected CatCrops dates for label year {year}")
    return relative.astype(np.int16)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def pack(root: Path, output: Path) -> dict[str, Any]:
    import h5py

    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing pack: {output}")
    rows_by_partition = {
        partition: _read_rows(root / str(partition[0]) / "L2A" / f"{partition[1]}.csv")
        for partition in PARTITIONS
    }
    total = sum(len(rows) for rows in rows_by_partition.values())
    max_length = max(
        int(row["sequencelength"])
        for rows in rows_by_partition.values()
        for row in rows
    )
    output.mkdir(parents=True)
    data = np.lib.format.open_memmap(
        output / "data.npy", mode="w+", dtype=np.float16, shape=(total, max_length, 11)
    )
    dates = np.lib.format.open_memmap(
        output / "dates.npy", mode="w+", dtype=np.int16, shape=(total, max_length)
    )
    dates[:] = PADDING_DAY
    lengths = np.lib.format.open_memmap(
        output / "lengths.npy", mode="w+", dtype=np.int16, shape=(total,)
    )
    labels = np.lib.format.open_memmap(
        output / "labels.npy", mode="w+", dtype=np.int16, shape=(total,)
    )
    years = np.lib.format.open_memmap(
        output / "years.npy", mode="w+", dtype=np.int16, shape=(total,)
    )
    regions = np.lib.format.open_memmap(
        output / "regions.npy", mode="w+", dtype=np.uint8, shape=(total,)
    )
    parcel_ids = np.lib.format.open_memmap(
        output / "parcel_ids.npy", mode="w+", dtype=np.int64, shape=(total,)
    )

    offset = 0
    ranges: dict[str, dict[str, int]] = {}
    class_names: dict[str, str] = {}
    started = time.time()
    for year, region in PARTITIONS:
        rows = rows_by_partition[(year, region)]
        start = offset
        hdf5_path = root / str(year) / "L2A" / f"{region}.h5"
        with h5py.File(hdf5_path, "r") as handle:
            for row in rows:
                values = np.asarray(handle[row["path"].lstrip("/")])
                length = len(values)
                if values.shape != (int(row["sequencelength"]), 12):
                    raise ValueError(f"shape mismatch for parcel {row['id']}")
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite values for parcel {row['id']}")
                data[offset, :length] = values[:, 1:].astype(np.float16)
                dates[offset, :length] = _relative_days(values[:, 0], year)
                lengths[offset] = length
                labels[offset] = int(row["classid"])
                years[offset] = year
                regions[offset] = int(region == "lleida")
                parcel_ids[offset] = int(row["id"])
                class_names[row["classid"]] = row["classname"]
                offset += 1
                if offset % 25_000 == 0:
                    print(json.dumps({"packed": offset, "total": total}), flush=True)
        ranges[f"{year}_{region}"] = {"start": start, "stop": offset, "samples": len(rows)}

    for array in (data, dates, lengths, labels, years, regions, parcel_ids):
        array.flush()
    manifest = {
        "source_root": str(root),
        "samples": total,
        "max_length": max_length,
        "features": FEATURES,
        "date_encoding": "signed days relative to January 1 of the label year",
        "padding_day": int(PADDING_DAY),
        "region_encoding": {"0": "baixter", "1": "lleida"},
        "class_names": class_names,
        "partitions": ranges,
        "seconds": time.time() - started,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(pack(args.root, args.output)), flush=True)


if __name__ == "__main__":
    main()
