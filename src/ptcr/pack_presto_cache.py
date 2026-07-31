"""Precompute fixed monthly Presto inputs for every packed EuroCropsML row."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ptcr.presto_data import to_presto_monthly


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.packed_root / "data.npy", mmap_mode="r")
    dates = np.load(args.packed_root / "dates.npy", mmap_mode="r")
    lengths = np.load(args.packed_root / "lengths.npy", mmap_mode="r")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = np.lib.format.open_memmap(
        args.output / "inputs.npy", mode="w+", dtype=np.float16, shape=(len(data), 12, 17)
    )
    mask = np.lib.format.open_memmap(
        args.output / "mask.npy", mode="w+", dtype=bool, shape=(len(data), 12, 17)
    )
    started = time.time()
    for row in range(len(data)):
        length = int(lengths[row])
        row_inputs, row_mask = to_presto_monthly(
            np.asarray(data[row, :length], dtype=np.float32),
            np.asarray(dates[row, :length], dtype=np.int64),
        )
        inputs[row] = row_inputs
        mask[row] = row_mask
        if (row + 1) % 25000 == 0:
            print(json.dumps({"rows": row + 1, "seconds": time.time() - started}), flush=True)
    inputs.flush()
    mask.flush()
    metadata = {
        "source": str(args.packed_root),
        "rows": len(data),
        "input_shape": list(inputs.shape),
        "mask_shape": list(mask.shape),
        "input_dtype": str(inputs.dtype),
        "seconds": time.time() - started,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
