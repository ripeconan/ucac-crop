"""Audit official EuroCropsML split JSONs without loading satellite arrays."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ptcr.hcat import parse_parcel_filename


def _partition_summary(files: list[str]) -> dict[str, Any]:
    parsed = [parse_parcel_filename(filename) for filename in files]
    classes = Counter(item.hcat for item in parsed)
    countries = Counter(item.country for item in parsed)
    regions = Counter(item.nuts3 for item in parsed)
    depths = Counter(len(item.path) for item in parsed)
    return {
        "samples": len(parsed),
        "unique_files": len({item.filename for item in parsed}),
        "classes": len(classes),
        "countries": dict(sorted(countries.items())),
        "nuts3_regions": len(regions),
        "hcat_depths": {str(key): value for key, value in sorted(depths.items())},
        "largest_classes": classes.most_common(20),
    }


def audit_split_file(path: Path) -> dict[str, Any]:
    """Summarize one official JSON split and cross-partition leakage."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected object in {path}, received {type(payload).__name__}")
    partitions = {key: value for key, value in payload.items() if isinstance(value, list)}
    file_sets = {key: set(value) for key, value in partitions.items()}
    overlaps: dict[str, int] = {}
    names = sorted(file_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlaps[f"{left}__{right}"] = len(file_sets[left] & file_sets[right])
    return {
        "path": str(path),
        "partitions": {
            key: _partition_summary(value) for key, value in sorted(partitions.items())
        },
        "partition_file_overlaps": overlaps,
    }


def audit_split_tree(root: Path) -> dict[str, Any]:
    """Audit every JSON file below a split directory."""
    files = sorted(root.rglob("*.json"))
    return {
        "split_root": str(root.resolve()),
        "json_files": len(files),
        "audits": [audit_split_file(path) for path in files],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_split_tree(args.split_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"json_files": result["json_files"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
