#!/usr/bin/env python3
"""Export paired month-end logits from the frozen Quinton seed checkpoints.

The development invocation is deliberately limited to 2019/fold 3.  Reading
2020/fold 4 requires an explicit frozen-manifest artifact created only after
the controller, hierarchy, thresholds, checkpoints, and evaluator are hashed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from export_quinton_prefix_logits import (
    acquisition_dates,
    batch_logits,
    inference_batches,
    model_from_config,
    month_prefix_lengths,
    prepare_field,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--current-run", type=Path, required=True)
    parser.add_argument("--history-run", type=Path, required=True)
    parser.add_argument("--year", choices=("2019", "2020"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--second-device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-readers", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=1024)
    parser.add_argument("--output-current", type=Path, required=True)
    parser.add_argument("--output-history", type=Path, required=True)
    parser.add_argument(
        "--frozen-manifest",
        type=Path,
        help="Required authorization manifest for the locked 2020/fold-4 export.",
    )
    return parser.parse_args()


def validate_role(args: argparse.Namespace) -> dict | None:
    if args.fold < 0 or args.fold >= 5:
        raise ValueError("fold must be in [0, 4]")
    if args.year == "2019":
        if args.fold != 3:
            raise ValueError("development export is frozen to 2019/fold 3")
        if args.frozen_manifest is not None:
            raise ValueError("2019 development export must not use a 2020 authorization")
        return None
    if args.fold != 4:
        raise ValueError("locked temporal evaluation is frozen to 2020/fold 4")
    if args.frozen_manifest is None:
        raise ValueError("2020 export requires --frozen-manifest")
    manifest = json.loads(args.frozen_manifest.read_text(encoding="utf-8"))
    if manifest.get("allow_2020_export") is not True:
        raise ValueError("frozen manifest does not authorize 2020 export")
    required = ("code_sha256", "checkpoint_sha256", "controller_sha256", "tree_sha256")
    missing = [key for key in required if not manifest.get(key)]
    if missing:
        raise ValueError(f"2020 authorization is incomplete: {missing}")
    return manifest


def read_array(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def upstream_loader_roles(field_ids: list[str], seed: int = 1) -> dict[str, list[str]]:
    """Reproduce the exact fold-4 train/validation/test roles in get_loaders.

    The upstream loader fixes ``ntest`` to the *first* KFold test size.  With
    103,602 fields this is 20,721, one larger than fold 4.  Consequently its
    validation role is the full fourth fold plus one deterministic boundary
    item from the preceding block.  Reproducing this detail is necessary for
    byte-identical partition hashes.
    """
    ordered = np.asarray(sorted(field_ids), dtype=object)
    shuffled = np.arange(len(ordered))
    np.random.RandomState(seed).shuffle(shuffled)
    blocks = np.array_split(np.arange(len(ordered)), 5)
    ntest = len(blocks[0])
    trainval_positions = np.concatenate(blocks[:4])
    roles = {
        "train": shuffled[trainval_positions[:-ntest]],
        "development": shuffled[trainval_positions[-ntest:]],
        "evaluation": shuffled[blocks[4]],
    }
    return {
        role: sorted(ordered[indices].astype(str).tolist())
        for role, indices in roles.items()
    }


def atomic_npz(path: Path, **arrays: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite posterior cache: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    authorization = validate_role(args)
    if args.output_current == args.output_history:
        raise ValueError("current and history outputs must differ")
    for output in (args.output_current, args.output_history):
        if output.exists():
            raise FileExistsError(f"refusing to overwrite posterior cache: {output}")

    current_config = json.loads((args.current_run / "config.json").read_text(encoding="utf-8"))
    history_config = json.loads((args.history_run / "config.json").read_text(encoding="utf-8"))
    current_manifest = json.loads(
        (args.current_run / "split_manifest.json").read_text(encoding="utf-8")
    )
    history_manifest = json.loads(
        (args.history_run / "split_manifest.json").read_text(encoding="utf-8")
    )
    if current_config["protocol"]["expert"] != "current":
        raise ValueError("--current-run is not a current expert")
    if history_config["protocol"]["expert"] != "history":
        raise ValueError("--history-run is not a history expert")
    seed = int(current_config["protocol"]["model_seed"])
    if int(history_config["protocol"]["model_seed"]) != seed:
        raise ValueError("current/history model seeds differ")
    if current_manifest["partitions"] != history_manifest["partitions"]:
        raise ValueError("current/history split manifests differ")

    meta = args.dataset_root / "META"
    labels = json.loads((meta / "labels.json").read_text(encoding="utf-8"))
    raw_dates = json.loads((meta / "dates.json").read_text(encoding="utf-8"))
    geomfeat = json.loads((meta / "geomfeat.json").read_text(encoding="utf-8"))
    import pickle  # local import keeps startup validation inexpensive

    with (args.dataset_root / "normvals_tot.pkl").open("rb") as handle:
        norm = pickle.load(handle)
    year_root = args.dataset_root / "DATA" / args.year
    field_universe = sorted(path.stem for path in year_root.glob("*.npy"))
    split_roles = upstream_loader_roles(field_universe, seed=1)
    previous_year = str(int(args.year) - 1)
    role = "development" if args.fold == 3 else "evaluation"
    selected = split_roles[role]
    missing_inputs = [
        field_id
        for field_id in selected
        if field_id not in labels[args.year]
        or field_id not in labels[previous_year]
        or field_id not in geomfeat
    ]
    if missing_inputs:
        raise ValueError(f"{len(missing_inputs)} frozen-role fields lack labels/geometry")
    expected_hash = current_manifest["partitions"][
        "development" if args.fold == 3 else "evaluation"
    ]["field_ids_sha256"]
    selected_hash = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    if selected_hash != expected_hash:
        raise ValueError("export field IDs do not match the frozen split manifest")

    geometry_values = np.asarray(list(geomfeat.values()), dtype=np.float64)
    geom_mean = geometry_values.mean(axis=0).astype(np.float32)
    geom_std = geometry_values.std(axis=0, ddof=1).astype(np.float32)
    calendar_dates, positions = acquisition_dates(args.year, raw_dates)
    prefix_lengths = month_prefix_lengths(calendar_dates, int(args.year))
    current_checkpoint = args.current_run / "best.pt"
    history_checkpoint = args.history_run / "best.pt"
    device = torch.device(args.device)
    second_device = torch.device(args.second_device)
    current_model = model_from_config(
        args.source, current_config, current_checkpoint, False, device
    )
    history_model = model_from_config(
        args.source, history_config, history_checkpoint, True, second_device
    )
    current_logits = np.empty(
        (len(selected), 12, int(current_config["num_classes"])), dtype=np.float32
    )
    history_logits = np.empty_like(current_logits)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(args.num_readers, 2)) as readers:
        infer_pool = ThreadPoolExecutor(max_workers=2)
        for indices in inference_batches(list(range(len(selected))), args.batch_size):
            raw_arrays = list(
                readers.map(
                    read_array,
                    [year_root / f"{selected[index]}.npy" for index in indices],
                )
            )
            fields = [
                prepare_field(
                    array,
                    selected[index],
                    geomfeat,
                    geom_mean,
                    geom_std,
                    int(labels[previous_year][selected[index]]),
                    int(current_config["num_classes"]),
                    norm,
                )
                for index, array in zip(indices, raw_arrays)
            ]
            current_future = infer_pool.submit(
                batch_logits, current_model, fields, positions, prefix_lengths, False, device
            )
            history_future = infer_pool.submit(
                batch_logits,
                history_model,
                fields,
                positions,
                prefix_lengths,
                True,
                second_device,
            )
            current_logits[indices] = current_future.result()
            history_logits[indices] = history_future.result()
            done = indices[-1] + 1
            if done % args.progress_every < len(indices) or done == len(selected):
                elapsed = time.monotonic() - started
                print(
                    f"year={args.year} fold={args.fold} seed={seed} "
                    f"done={done}/{len(selected)} rate={done / max(elapsed, 1e-9):.1f}/s",
                    flush=True,
                )
        infer_pool.shutdown(wait=True)

    common = {
        "labels": np.asarray([labels[args.year][field_id] for field_id in selected], dtype=np.int16),
        "previous_labels": np.asarray(
            [labels[previous_year][field_id] for field_id in selected], dtype=np.int16
        ),
        "field_ids": np.asarray(selected),
        "official_folds": np.full(len(selected), args.fold, dtype=np.int8),
        "upstream_loader_role": np.asarray(role),
        "prefix_lengths": prefix_lengths,
        "acquisition_dates": np.asarray([value.isoformat() for value in calendar_dates]),
        "year": np.asarray(args.year),
        "model_seed": np.asarray(seed),
        "split_seed": np.asarray(1),
        "field_ids_sha256": np.asarray(selected_hash),
        "current_checkpoint_sha256": np.asarray(sha256_file(current_checkpoint)),
        "history_checkpoint_sha256": np.asarray(sha256_file(history_checkpoint)),
        "locked_2020_authorization_sha256": np.asarray(
            "" if authorization is None else sha256_file(args.frozen_manifest)
        ),
    }
    atomic_npz(args.output_current, logits=current_logits, model_kind=np.asarray("current"), **common)
    atomic_npz(args.output_history, logits=history_logits, model_kind=np.asarray("history"), **common)
    print(
        json.dumps(
            {
                "seed": seed,
                "year": args.year,
                "fold": args.fold,
                "fields": len(selected),
                "elapsed_seconds": time.monotonic() - started,
                "target_2020_read": args.year == "2020",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
