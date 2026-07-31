#!/usr/bin/env python3
"""Freeze Quinton fold-3 seed caches, their ensemble, and one shared hierarchy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ptcr.confusion_tree import build_confusion_tree, save_tree_artifact, tree_fingerprint
from ptcr.run_branch_local_prior_controller import _quinton_roles, _softmax32

SEEDS = (0, 7, 42)
COMMON_KEYS = (
    "labels",
    "previous_labels",
    "field_ids",
    "official_folds",
    "prefix_lengths",
    "acquisition_dates",
    "year",
    "split_seed",
    "field_ids_sha256",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        return {key: np.asarray(cache[key]) for key in cache.files}


def atomic_npz(path: Path, **arrays: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def atomic_json(path: Path, payload: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    caches: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    paths: dict[tuple[int, str], Path] = {}
    reference: dict[str, np.ndarray] | None = None
    for seed in SEEDS:
        for kind in ("current", "history"):
            path = args.cache_root / f"seed{seed}_{kind}.npz"
            arrays = load_npz(path)
            paths[(seed, kind)] = path
            caches[(seed, kind)] = arrays
            if str(arrays["year"].item()) != "2019":
                raise ValueError(f"development cache is not 2019: {path}")
            if set(arrays["official_folds"].astype(int).tolist()) != {3}:
                raise ValueError(f"development cache is not exclusively fold 3: {path}")
            if int(arrays["model_seed"].item()) != seed:
                raise ValueError(f"model-seed provenance mismatch: {path}")
            if str(arrays["model_kind"].item()) != kind:
                raise ValueError(f"expert-kind provenance mismatch: {path}")
            if reference is None:
                reference = arrays
            for key in COMMON_KEYS:
                if not np.array_equal(arrays[key], reference[key]):
                    raise ValueError(f"development caches disagree on {key}: {path}")
    assert reference is not None

    ensemble_paths = {}
    for kind in ("current", "history"):
        probabilities = np.stack(
            [_softmax32(caches[(seed, kind)]["logits"].copy()) for seed in SEEDS]
        ).mean(axis=0, dtype=np.float64).astype(np.float32)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        output = args.output_root / f"ensemble_{kind}.npz"
        common = {key: reference[key] for key in COMMON_KEYS}
        atomic_npz(
            output,
            logits=np.log(np.clip(probabilities, 1e-12, 1.0)).astype(np.float32),
            model_kind=np.asarray(kind),
            model_seed=np.asarray(-1),
            ensemble_member_seeds=np.asarray(SEEDS, dtype=np.int16),
            ensemble_member_cache_sha256=np.asarray(
                [sha256_file(paths[(seed, kind)]) for seed in SEEDS]
            ),
            **common,
        )
        ensemble_paths[kind] = output

    roles = _quinton_roles(reference["field_ids"].astype(str))
    train = roles == "train"
    seed0_current = _softmax32(caches[(0, "current")]["logits"].copy())
    tree = build_confusion_tree(
        seed0_current[train], reference["labels"].astype(np.int64)[train], early_fraction=0.5
    )
    tree_path = args.output_root / "shared_tree_seed0_trainrole.npz"
    if tree_path.exists():
        raise FileExistsError(f"refusing to overwrite: {tree_path}")
    save_tree_artifact(
        tree_path,
        tree,
        {
            "scope": "Quinton 2019 official fold3 internal train role only",
            "seed_source": 0,
            "roles_sha256": hashlib.sha256(roles.astype("U10").tobytes()).hexdigest(),
            "field_ids_sha256": str(reference["field_ids_sha256"].item()),
            "tree_fingerprint": tree_fingerprint(tree),
            "target_2020_read": False,
        },
    )
    payload = {
        "schema_version": 1,
        "scope": "Quinton spatiotemporal fold3 development foundation",
        "seeds": list(SEEDS),
        "n_fields": len(reference["field_ids"]),
        "year": "2019",
        "official_fold": 3,
        "internal_role_counts": {
            role: int(np.sum(roles == role)) for role in ("train", "selection", "evaluation")
        },
        "tree_path": str(tree_path),
        "tree_sha256": sha256_file(tree_path),
        "tree_fingerprint": tree_fingerprint(tree),
        "seed_cache_sha256": {
            f"seed{seed}_{kind}": sha256_file(paths[(seed, kind)])
            for seed in SEEDS
            for kind in ("current", "history")
        },
        "ensemble_cache_sha256": {
            kind: sha256_file(path) for kind, path in ensemble_paths.items()
        },
        "target_2020_read": False,
    }
    atomic_json(args.output_root / "development_foundation.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
