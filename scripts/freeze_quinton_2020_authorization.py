#!/usr/bin/env python3
"""Create the irreversible authorization artifact for Quinton 2020 export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

SEEDS = (0, 7, 42)
MEMBERS = ("seed0", "seed7", "seed42", "ensemble")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def combined_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda value: str(value)):
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--controller-root", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--code", type=Path, action="append", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite authorization: {args.output}")
    if len(args.code_commit) != 40 or any(c not in "0123456789abcdef" for c in args.code_commit):
        raise ValueError("--code-commit must be a full lowercase Git commit")

    checkpoint_hashes = {}
    split_hashes = {}
    for seed in SEEDS:
        for kind in ("current", "history"):
            run = args.training_root / f"{kind}_seed{seed}"
            runtime = json.loads((run / "runtime.json").read_text(encoding="utf-8"))
            if int(runtime["epochs"]) != 100 or runtime.get("target_2020_read") is not False:
                raise ValueError(f"training run is incomplete or contaminated: {run}")
            key = f"seed{seed}_{kind}"
            checkpoint_hashes[key] = sha256_file(run / "best.pt")
            split_hashes[key] = sha256_file(run / "split_manifest.json")
    partition_payloads = []
    for seed in SEEDS:
        for kind in ("current", "history"):
            path = args.training_root / f"{kind}_seed{seed}" / "split_manifest.json"
            partition_payloads.append(
                json.loads(path.read_text(encoding="utf-8"))["partitions"]
            )
    if any(value != partition_payloads[0] for value in partition_payloads[1:]):
        raise ValueError("the six training runs do not share one split")

    members = {}
    controller_hashes = {}
    certificate_hashes = {}
    for member in MEMBERS:
        current = args.development_root / f"{member}_current.npz"
        history = args.development_root / f"{member}_history.npz"
        controller = args.controller_root / member / "controller.json"
        controller_model = args.controller_root / member / "controller.pt"
        certificate = args.controller_root / member / "certificate_p3.json"
        controller_payload = json.loads(controller.read_text(encoding="utf-8"))
        if controller_payload["provenance"].get("target_or_locked_holdout_read") is not False:
            raise ValueError(f"controller read a locked endpoint: {controller}")
        controller_hashes[member] = sha256_file(controller)
        certificate_hashes[member] = sha256_file(certificate)
        members[member] = {
            "development_current_sha256": sha256_file(current),
            "development_history_sha256": sha256_file(history),
            "controller_sha256": controller_hashes[member],
            "controller_model_sha256": sha256_file(controller_model),
            "certificate_sha256": certificate_hashes[member],
        }

    code_paths = [path.resolve() for path in args.code]
    missing_code = [str(path) for path in code_paths if not path.is_file()]
    if missing_code:
        raise FileNotFoundError(f"authorization code paths are missing: {missing_code}")
    payload = {
        "schema_version": 1,
        "scope": "Quinton 2020 official-fold4 one-shot spatiotemporal robustness",
        "allow_2020_export": True,
        "code_commit": args.code_commit,
        "code_sha256": combined_sha256(code_paths),
        "code_files": {str(path): sha256_file(path) for path in code_paths},
        "checkpoint_sha256": checkpoint_hashes,
        "split_manifest_sha256": split_hashes,
        "shared_partitions": partition_payloads[0],
        "controller_sha256": controller_hashes,
        "certificate_sha256": certificate_hashes,
        "tree_sha256": sha256_file(args.tree),
        "members": members,
        "rules": {
            "year": 2020,
            "official_fold": 4,
            "persistence_cutoffs": 3,
            "model_seeds": list(SEEDS),
            "ensemble": "equal-weight arithmetic mean of member probabilities",
            "confirmation_status": "robustness_not_clean_N3",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
