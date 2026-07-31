"""Inspect a EuroCropsML preprocessed ZIP before expensive extraction."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.hcat import parse_parcel_filename


def _array_summary(array: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    if np.issubdtype(array.dtype, np.datetime64):
        result["min"] = str(array.min())
        result["max"] = str(array.max())
    elif np.issubdtype(array.dtype, np.number) and array.size:
        result["min"] = float(np.nanmin(array))
        result["max"] = float(np.nanmax(array))
    return result


def audit_archive(path: Path, sample_count: int) -> dict[str, Any]:
    """Read ZIP metadata and a deterministic set of sample arrays."""
    with zipfile.ZipFile(path) as archive:
        npz_names = sorted(name for name in archive.namelist() if name.endswith(".npz"))
        parsed = [parse_parcel_filename(name) for name in npz_names]
        countries = Counter(item.country for item in parsed)
        classes = Counter(item.hcat for item in parsed)
        regions = Counter(item.nuts3 for item in parsed)
        if not npz_names:
            samples: list[dict[str, Any]] = []
        else:
            indices = np.linspace(0, len(npz_names) - 1, min(sample_count, len(npz_names)))
            samples = []
            for index in sorted({int(value) for value in indices}):
                name = npz_names[index]
                with archive.open(name) as handle, np.load(
                    io.BytesIO(handle.read()), allow_pickle=False
                ) as arrays:
                    samples.append(
                        {
                            "name": name,
                            "arrays": {
                                key: _array_summary(arrays[key]) for key in sorted(arrays.files)
                            },
                        }
                    )
    return {
        "archive": str(path.resolve()),
        "npz_files": len(npz_names),
        "countries": dict(sorted(countries.items())),
        "classes": len(classes),
        "nuts3_regions": len(regions),
        "largest_classes": classes.most_common(20),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12)
    args = parser.parse_args()
    result = audit_archive(args.archive, args.sample_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"npz_files": result["npz_files"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
