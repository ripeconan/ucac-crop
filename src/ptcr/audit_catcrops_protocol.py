"""Freeze auditable CatCrops 2022-to-2023 split artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.catcrops_data import build_catcrops_protocol


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_protocols(
    packed_root: Path,
    output: Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Write the two distinct splits underlying the four history/target runs."""

    if output.exists():
        raise FileExistsError(f"refusing to overwrite protocol directory: {output}")
    output.mkdir(parents=True)
    protocols: dict[str, Any] = {}
    for target_mode in ("all", "exclude_same_id"):
        protocol = build_catcrops_protocol(
            packed_root,
            validation_fraction=validation_fraction,
            seed=seed,
            target_mode=target_mode,
        )
        artifact = output / f"split_{target_mode}.npz"
        np.savez_compressed(
            artifact,
            train=protocol.train_indices,
            validation=protocol.validation_indices,
            target_test=protocol.test_indices,
        )
        protocols[target_mode] = {
            "classes": list(protocol.classes),
            "train_samples": len(protocol.train_indices),
            "validation_samples": len(protocol.validation_indices),
            "target_test_samples": len(protocol.test_indices),
            "train_only_source_strata": [
                {"region": region, "label": label, "samples": samples}
                for region, label, samples in protocol.train_only_source_strata
            ],
            "split_sha256": protocol.split_sha256,
            "artifact": artifact.name,
            "artifact_sha256": _sha256(artifact),
        }
    result = {
        "packed_root": str(packed_root.resolve()),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "protocols": protocols,
        "run_grid": [
            {"history": history, "target_mode": target_mode, "features": "s2"}
            for history in ("current_year", "two_year")
            for target_mode in ("all", "exclude_same_id")
        ],
    }
    (output / "protocol.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = freeze_protocols(
        args.packed_root,
        args.output,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    print(json.dumps({"status": "complete", "protocols": result["protocols"]}))


if __name__ == "__main__":
    main()
