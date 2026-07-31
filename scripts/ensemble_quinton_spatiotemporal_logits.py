#!/usr/bin/env python3
"""Create equal-weight probability ensembles from the three Quinton seed caches."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ptcr.run_branch_local_prior_controller import _softmax32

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
    "locked_2020_authorization_sha256",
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--year", choices=("2019", "2020"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output-current", type=Path, required=True)
    parser.add_argument("--output-history", type=Path, required=True)
    args = parser.parse_args()
    if (args.year, args.fold) not in (("2019", 3), ("2020", 4)):
        raise ValueError("only frozen 2019/fold3 or locked 2020/fold4 roles are valid")

    for kind, output in (
        ("current", args.output_current),
        ("history", args.output_history),
    ):
        paths = [args.cache_root / f"seed{seed}_{kind}.npz" for seed in SEEDS]
        caches = [load_npz(path) for path in paths]
        reference = caches[0]
        keys = COMMON_KEYS if args.year == "2020" else COMMON_KEYS[:-1]
        for path, cache, seed in zip(paths, caches, SEEDS):
            if str(cache["year"].item()) != args.year:
                raise ValueError(f"year mismatch: {path}")
            if set(cache["official_folds"].astype(int).tolist()) != {args.fold}:
                raise ValueError(f"fold mismatch: {path}")
            if int(cache["model_seed"].item()) != seed:
                raise ValueError(f"seed mismatch: {path}")
            if str(cache["model_kind"].item()) != kind:
                raise ValueError(f"kind mismatch: {path}")
            for key in keys:
                if not np.array_equal(cache[key], reference[key]):
                    raise ValueError(f"member caches disagree on {key}: {path}")
        probabilities = np.stack(
            [_softmax32(cache["logits"].copy()) for cache in caches]
        ).mean(axis=0, dtype=np.float64).astype(np.float32)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        common = {key: reference[key] for key in keys}
        atomic_npz(
            output,
            logits=np.log(np.clip(probabilities, 1e-12, 1.0)).astype(np.float32),
            model_kind=np.asarray(kind),
            model_seed=np.asarray(-1),
            ensemble_member_seeds=np.asarray(SEEDS, dtype=np.int16),
            ensemble_member_cache_sha256=np.asarray(
                [sha256_file(path) for path in paths]
            ),
            **common,
        )
        print(f"wrote={output} year={args.year} fold={args.fold} kind={kind}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
