"""Freeze and assemble genuine independently trained ProHOC depth logits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.hcat import hcat_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_level_spec(classes: tuple[str, ...], depth: int) -> dict[str, Any]:
    """Build one mutually-exclusive absolute HCAT-depth partition.

    HCAT paths are not equally deep.  A requested absolute depth is accepted
    only if every source class reaches it; this prevents terminal categories
    from being silently padded or reused at several classifier depths.
    """

    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("base classes must contain at least two unique HCAT codes")
    if depth < 1:
        raise ValueError("HCAT depth must be positive")
    paths = [hcat_path(code) for code in classes]
    too_shallow = [code for code, path in zip(classes, paths) if len(path) < depth]
    if too_shallow:
        raise ValueError(
            f"{len(too_shallow)} source classes do not reach absolute HCAT depth {depth}"
        )
    assignments = [path[depth - 1] for path in paths]
    nodes = tuple(sorted(set(assignments)))
    node_to_index = {node: index for index, node in enumerate(nodes)}
    mapping = [node_to_index[node] for node in assignments]
    return {
        "schema_version": 1,
        "level_index": depth,
        "hcat_absolute_depth": depth,
        "base_classes": list(classes),
        "level_nodes": list(nodes),
        "base_to_level": mapping,
    }


def write_preparation(
    base_logits: Path, output: Path, coarse_depths: tuple[int, ...]
) -> dict[str, Any]:
    metadata_path = base_logits / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes = tuple(str(value) for value in metadata["classes"])
    if not coarse_depths or len(set(coarse_depths)) != len(coarse_depths):
        raise ValueError("coarse depths must be a non-empty unique sequence")
    output.mkdir(parents=True, exist_ok=True)
    specs = []
    for depth in coarse_depths:
        spec = build_level_spec(classes, depth)
        path = output / f"hcat_depth{depth}_label_map.json"
        path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        specs.append(
            {
                "depth": depth,
                "nodes": len(spec["level_nodes"]),
                "label_map": str(path.resolve()),
                "sha256": _sha256(path),
            }
        )
    result = {
        "schema_version": 1,
        "base_logits": str(base_logits.resolve()),
        "base_metadata_sha256": _sha256(metadata_path),
        "base_classes": len(classes),
        "coarse_levels": specs,
        "rule": (
            "absolute HCAT depths reached by every source class; no terminal-node "
            "padding and no invented taxonomy nodes"
        ),
    }
    (output / "preparation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def assemble(
    base_logits: Path,
    output: Path,
    level_pairs: tuple[tuple[Path, Path], ...],
) -> dict[str, Any]:
    """Assemble absolute paths and adjacent parent maps for evaluation."""

    base_metadata = json.loads(
        (base_logits / "metadata.json").read_text(encoding="utf-8")
    )
    classes = tuple(str(value) for value in base_metadata["classes"])
    levels: list[dict[str, Any]] = [
        {
            "level_index": 0,
            "nodes": [f"leaf:{code}" for code in classes],
            "validation_logits": str((base_logits / "validation_logits.npy").resolve()),
            "target_test_logits": str((base_logits / "target_test_logits.npy").resolve()),
            "source": "frozen fine classifier",
        }
    ]
    parent_maps: list[list[int]] = []
    previous_spec: dict[str, Any] | None = None
    for label_map, logits_dir in level_pairs:
        spec = json.loads(label_map.read_text(encoding="utf-8"))
        if tuple(spec["base_classes"]) != classes:
            raise ValueError(f"base classes disagree in {label_map}")
        level_metadata = json.loads(
            (logits_dir / "metadata.json").read_text(encoding="utf-8")
        )
        if tuple(level_metadata["classes"]) != tuple(spec["level_nodes"]):
            raise ValueError(f"level logits disagree with label map {label_map}")
        for filename in ("validation_logits.npy", "target_test_logits.npy", "_SUCCESS"):
            if not (logits_dir / filename).is_file():
                raise FileNotFoundError(logits_dir / filename)
        if previous_spec is not None:
            raise ValueError(
                "current assembler supports fine plus one official coarse partition; "
                "multiple unequal-depth HCAT partitions require explicit non-overlap handling"
            )
        parent_maps.append([int(value) for value in spec["base_to_level"]])
        levels.append(
            {
                "level_index": int(spec["level_index"]),
                "nodes": list(spec["level_nodes"]),
                "validation_logits": str(
                    (logits_dir / "validation_logits.npy").resolve()
                ),
                "target_test_logits": str(
                    (logits_dir / "target_test_logits.npy").resolve()
                ),
                "label_map": str(label_map.resolve()),
                "source": "independently trained hierarchy-depth classifier",
            }
        )
        previous_spec = spec
    if len(levels) != 2:
        raise ValueError("genuine ProHOC assembly requires one independent coarse level")
    result = {
        "schema_version": 1,
        "baseline": "ProHOC compprob with independently trained fine/coarse networks",
        "levels": levels,
        "parent_maps": parent_maps,
    }
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.json"
    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "_SUCCESS").write_text(_sha256(metadata_path) + "\n", encoding="utf-8")
    return result


def _parse_level(value: str) -> tuple[Path, Path]:
    try:
        label_map, logits = value.split("=", maxsplit=1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected LABEL_MAP=LOGITS_DIR") from error
    return Path(label_map), Path(logits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coarse-depths", type=int, nargs="+", default=[2])
    parser.add_argument(
        "--assemble-level",
        type=_parse_level,
        action="append",
        help="After inference, assemble LABEL_MAP=LOGITS_DIR (currently exactly one)",
    )
    args = parser.parse_args()
    if args.assemble_level:
        result = assemble(
            args.base_logits, args.output, tuple(args.assemble_level)
        )
        print(json.dumps({"status": "assembled", "levels": len(result["levels"])}))
    else:
        result = write_preparation(
            args.base_logits, args.output, tuple(args.coarse_depths)
        )
        print(json.dumps({"status": "prepared", **result}))


if __name__ == "__main__":
    main()
