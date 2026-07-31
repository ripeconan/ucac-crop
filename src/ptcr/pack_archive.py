"""Pack selected EuroCropsML NPZ members into contiguous NumPy arrays."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from ptcr.hcat import parse_parcel_filename

_ARCHIVE: zipfile.ZipFile | None = None
_DATA: np.memmap | None = None
_DATES: np.memmap | None = None
_CENTERS: np.memmap | None = None
_LENGTHS: np.memmap | None = None
_MAX_LENGTH = 0


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_filenames(split_paths: list[Path]) -> list[str]:
    selected: set[str] = set()
    for path in split_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for value in payload.values():
            if isinstance(value, list):
                selected.update(value)
    return sorted(selected)


def _init_worker(archive: str, output: str, max_length: int) -> None:
    global _ARCHIVE, _DATA, _DATES, _CENTERS, _LENGTHS, _MAX_LENGTH
    _ARCHIVE = zipfile.ZipFile(archive)
    output_path = Path(output)
    _DATA = np.load(output_path / "data.npy", mmap_mode="r+")
    _DATES = np.load(output_path / "dates.npy", mmap_mode="r+")
    _CENTERS = np.load(output_path / "centers.npy", mmap_mode="r+")
    _LENGTHS = np.load(output_path / "lengths.npy", mmap_mode="r+")
    _MAX_LENGTH = max_length


def _pack_one(task: tuple[int, str, str]) -> tuple[int, int]:
    index, member, filename = task
    assert _ARCHIVE is not None
    assert _DATA is not None and _DATES is not None
    assert _CENTERS is not None and _LENGTHS is not None
    with _ARCHIVE.open(member) as handle, np.load(
        io.BytesIO(handle.read()), allow_pickle=False
    ) as arrays:
        data = np.asarray(arrays["data"])
        dates = np.asarray(arrays["dates"]).astype("datetime64[D]")
        center = np.asarray(arrays["center"], dtype=np.float32).reshape(-1)
    if data.ndim != 2 or data.shape[1] != 13:
        raise ValueError(f"Expected [time, 13] data in {filename}, received {data.shape}")
    length = data.shape[0]
    if length > _MAX_LENGTH:
        raise ValueError(f"{filename} has {length} observations; max is {_MAX_LENGTH}")
    if center.size != 2:
        raise ValueError(f"Expected two center coordinates in {filename}, received {center.shape}")

    row_data = np.zeros((_MAX_LENGTH, 13), dtype=np.float16)
    row_dates = np.full(_MAX_LENGTH, -1, dtype=np.int16)
    row_data[:length] = (data.astype(np.float32) * 1e-4).astype(np.float16)
    years = dates.astype("datetime64[Y]")
    day_of_year = (dates - years).astype(np.int16)
    row_dates[:length] = day_of_year
    _DATA[index] = row_data
    _DATES[index] = row_dates
    _CENTERS[index] = center
    _LENGTHS[index] = length
    return index, length


def pack_archive(
    archive_path: Path,
    split_paths: list[Path],
    output: Path,
    max_length: int,
    workers: int,
) -> dict[str, Any]:
    """Pack the union of filenames referenced by one or more split JSONs."""
    selected = _selected_filenames(split_paths)
    print(f"selected_filenames={len(selected)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    success_marker = output / "_SUCCESS"
    if success_marker.exists():
        raise FileExistsError(f"Packed dataset is already complete: {success_marker}")

    with zipfile.ZipFile(archive_path) as archive:
        members: dict[str, str] = {}
        duplicates: set[str] = set()
        for name in archive.namelist():
            if not name.endswith(".npz"):
                continue
            basename = name.rsplit("/", maxsplit=1)[-1]
            if basename in members:
                duplicates.add(basename)
            members[basename] = name
    print(f"archive_npz_members={len(members)}", flush=True)
    if duplicates:
        raise ValueError(f"Archive contains duplicate basenames, e.g. {sorted(duplicates)[:5]}")
    missing = sorted(set(selected) - members.keys())
    if missing:
        raise FileNotFoundError(f"Archive is missing {len(missing)} selected files: {missing[:5]}")

    count = len(selected)
    print(f"allocating_data_shape={(count, max_length, 13)}", flush=True)
    np.lib.format.open_memmap(
        output / "data.npy", mode="w+", dtype=np.float16, shape=(count, max_length, 13)
    ).flush()
    print("allocated=data.npy", flush=True)
    np.lib.format.open_memmap(
        output / "dates.npy", mode="w+", dtype=np.int16, shape=(count, max_length)
    ).flush()
    print("allocated=dates.npy", flush=True)
    np.lib.format.open_memmap(
        output / "centers.npy", mode="w+", dtype=np.float32, shape=(count, 2)
    ).flush()
    print("allocated=centers.npy", flush=True)
    np.lib.format.open_memmap(
        output / "lengths.npy", mode="w+", dtype=np.int16, shape=(count,)
    ).flush()
    print("allocated=lengths.npy", flush=True)

    tasks = [(index, members[filename], filename) for index, filename in enumerate(selected)]
    lengths = np.empty(count, dtype=np.int16)
    context = mp.get_context("spawn")
    with context.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(str(archive_path), str(output), max_length),
    ) as pool:
        for index, length in tqdm(
            pool.imap_unordered(_pack_one, tasks, chunksize=64), total=count, unit="parcel"
        ):
            lengths[index] = length

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "filename", "country", "nuts3", "hcat", "hcat_depth", "length"])
        for index, (filename, length) in enumerate(zip(selected, lengths, strict=True)):
            item = parse_parcel_filename(filename)
            writer.writerow(
                [index, filename, item.country, item.nuts3, item.hcat, len(item.path), int(length)]
            )

    metadata = {
        "archive": str(archive_path.resolve()),
        "archive_sha256": _sha256(archive_path),
        "split_files": [str(path.resolve()) for path in split_paths],
        "samples": count,
        "max_length": max_length,
        "bands": ["01", "02", "03", "04", "05", "06", "07", "08", "8A", "09", "10", "11", "12"],
        "reflectance_scale": 1e-4,
        "workers": workers,
        "pid": os.getpid(),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    success_marker.write_text(json.dumps({"samples": count}), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--split", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=366)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()
    result = pack_archive(args.archive, args.split, args.output, args.max_length, args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
