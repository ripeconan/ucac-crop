#!/usr/bin/env python3
"""Verify a copied NRW B0 artifact tree against its frozen provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--long-root", required=True)
    parser.add_argument("--packed-root", required=True)
    parser.add_argument("--canary", required=True)
    parser.add_argument("--canary-sha256", required=True)
    parser.add_argument("--model-root")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    raw_root = Path(args.raw_root)
    long_root = Path(args.long_root)
    failures = []
    raw_bytes = long_bytes = 0
    for task in manifest["tasks"]:
        download = task["downloads"][0]
        raw = raw_root / download["name"]
        if not raw.is_file():
            failures.append(f"missing raw: {raw.name}")
        else:
            raw_bytes += raw.stat().st_size
            if raw.stat().st_size != int(download["bytes"]):
                failures.append(f"raw size: {raw.name}")
            elif sha256(raw) != download["sha256"]:
                failures.append(f"raw sha256: {raw.name}")

        converted = task["converted"]
        # The manifest may have been produced on Windows and therefore contain
        # backslashes even when this audit runs on Linux.
        long = long_root / Path(converted["path"].replace("\\", "/")).name
        if not long.is_file():
            failures.append(f"missing parquet: {long.name}")
        else:
            long_bytes += long.stat().st_size
            if sha256(long) != converted["sha256"]:
                failures.append(f"parquet sha256: {long.name}")

    packed_root = Path(args.packed_root)
    packed = []
    for metadata_path in sorted(packed_root.glob("nrw_b0_*.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        data_path = metadata_path.with_suffix(".npz")
        actual = sha256(data_path) if data_path.is_file() else None
        expected = metadata["packed_sha256"]
        packed.append({"name": data_path.name, "sha256": actual})
        if actual != expected:
            failures.append(f"packed sha256: {data_path.name}")

    canary = Path(args.canary)
    canary_actual = sha256(canary) if canary.is_file() else None
    if canary_actual != args.canary_sha256:
        failures.append(f"canary sha256: {canary.name}")

    models = []
    if args.model_root:
        model_root = Path(args.model_root)
        for result_path in sorted(model_root.glob("nrw_b0_*.json")):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            checkpoint = Path(result["checkpoint"])
            logits = Path(result["logits"])
            checkpoint_sha = sha256(checkpoint) if checkpoint.is_file() else None
            logits_sha = sha256(logits) if logits.is_file() else None
            if checkpoint_sha != result["checkpoint_sha256"]:
                failures.append(f"checkpoint sha256: {checkpoint.name}")
            if logits_sha != result["logits_sha256"]:
                failures.append(f"logits sha256: {logits.name}")
            models.append({"kind": result["kind"], "arm": result["arm"],
                           "seed": result["seed"], "best_epoch": result["best_epoch"]})
        expected_models = {(kind, arm, seed) for kind in ("full", "core")
                           for arm in ("s2", "s2s1") for seed in (0, 7, 42)}
        actual_models = {(row["kind"], row["arm"], row["seed"]) for row in models}
        if actual_models != expected_models or len(models) != 12:
            failures.append("model factorial is incomplete or duplicated")

    result = {
        "tasks": len(manifest["tasks"]),
        "raw_files": len(list(raw_root.glob("*.csv"))),
        "raw_bytes": raw_bytes,
        "parquet_files": len(list(long_root.glob("*.parquet"))),
        "parquet_bytes": long_bytes,
        "packed": packed,
        "models": models,
        "canary_sha256": canary_actual,
        "failures": failures,
        "verdict": "PASS" if not failures else "FAIL",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
