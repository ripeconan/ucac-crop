#!/usr/bin/env python3
"""Create a fixed equal-weight deep-ensemble posterior cache for NRW."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .nrw_b0_utils import sha256_file


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values -= values.max(axis=-1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=-1, keepdims=True)


def run(args: argparse.Namespace) -> dict:
    paths = [Path(item) for item in args.inputs]
    caches = []
    for path in paths:
        handle = np.load(path, allow_pickle=False)
        caches.append({key: handle[key] for key in handle.files})
    reference = caches[0]
    for cache in caches[1:]:
        for key in ("labels", "previous_labels", "parcel_ids", "years", "roles", "blocks"):
            if not np.array_equal(reference[key].astype(str), cache[key].astype(str)):
                raise AssertionError(f"Ensemble caches are not aligned on {key}")
    probabilities = np.mean([_softmax(cache["logits"]) for cache in caches], axis=0)
    log_probabilities = np.log(np.clip(probabilities, 1e-12, 1.0)).astype(np.float16)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, logits=log_probabilities,
        labels=reference["labels"], previous_labels=reference["previous_labels"],
        parcel_ids=reference["parcel_ids"], years=reference["years"],
        roles=reference["roles"].astype(str), blocks=reference["blocks"].astype(str))
    result = {
        "schema_version": 1,
        "rule": "equal-weight arithmetic mean of seed posterior probabilities",
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
        "output": str(output), "output_sha256": sha256_file(output),
        "n_members": len(paths),
    }
    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
