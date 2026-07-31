"""Audit one source-to-target EuroCropsML transfer scenario."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ptcr.hcat import ParcelKey, parse_parcel_filename


def _load_partitions(path: Path) -> dict[str, list[ParcelKey]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        partition: [parse_parcel_filename(filename) for filename in filenames]
        for partition, filenames in payload.items()
        if isinstance(filenames, list)
    }


def _supported_nodes(items: list[ParcelKey]) -> set[str]:
    return {node for item in items for node in item.path}


def _deepest_supported_ancestor(item: ParcelKey, supported: set[str]) -> tuple[str, int]:
    candidates = [(node, depth) for depth, node in enumerate(item.path, start=1) if node in supported]
    if not candidates:
        return "__root__", 0
    return candidates[-1]


def audit_scenario(source_path: Path, target_path: Path) -> dict[str, Any]:
    """Measure label overlap and reachable target specificity from source labels."""
    source = _load_partitions(source_path)
    target = _load_partitions(target_path)
    source_items = [item for items in source.values() for item in items]
    source_classes = {item.hcat for item in source_items}
    supported_nodes = _supported_nodes(source_items)
    target_items = [item for items in target.values() for item in items]
    target_classes = {item.hcat for item in target_items}

    per_partition: dict[str, Any] = {}
    for partition, items in sorted(target.items()):
        unseen = [item for item in items if item.hcat not in source_classes]
        reachable_depth = Counter()
        reachable_nodes = Counter()
        for item in unseen:
            node, depth = _deepest_supported_ancestor(item, supported_nodes)
            reachable_depth[depth] += 1
            reachable_nodes[node] += 1
        per_partition[partition] = {
            "samples": len(items),
            "classes": len({item.hcat for item in items}),
            "source_unseen_samples": len(unseen),
            "source_unseen_fraction": len(unseen) / len(items) if items else 0.0,
            "source_unseen_classes": len({item.hcat for item in unseen}),
            "deepest_supported_ancestor_depth": {
                str(depth): count for depth, count in sorted(reachable_depth.items())
            },
            "largest_reachable_ancestors": reachable_nodes.most_common(20),
        }

    source_files = {item.filename for item in source_items}
    target_files = {item.filename for item in target_items}
    return {
        "source_split": str(source_path.resolve()),
        "target_split": str(target_path.resolve()),
        "source_samples": len(source_items),
        "target_samples": len(target_items),
        "source_classes": len(source_classes),
        "target_classes": len(target_classes),
        "shared_classes": len(source_classes & target_classes),
        "source_only_classes": sorted(source_classes - target_classes),
        "target_only_classes": sorted(target_classes - source_classes),
        "source_target_file_overlap": len(source_files & target_files),
        "target_partitions": per_partition,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_scenario(args.source_split, args.target_split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "shared_classes": result["shared_classes"],
                "target_only_classes": len(result["target_only_classes"]),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
