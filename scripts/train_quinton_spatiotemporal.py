#!/usr/bin/env python3
"""Train one Quinton current/history backbone without constructing 2020 data."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

YEARS = ("2018", "2019")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parcel_id(pid: str) -> str:
    if not (pid.endswith("_2018") or pid.endswith("_2019")):
        raise ValueError(f"unexpected PID format: {pid}")
    return pid[:-5]


def hash_ids(values: set[str]) -> str:
    payload = "\n".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ids_for_indices(merged, indices: list[int]) -> tuple[set[str], Counter[str]]:
    counts = Counter(parcel_id(str(merged.pid[int(index)])) for index in indices)
    return set(counts), counts


def validate_split(train_loader, val_loader, test_loaders, merged) -> dict:
    train_ids, train_counts = ids_for_indices(merged, list(train_loader.sampler.indices))
    val_ids, val_counts = ids_for_indices(merged, list(val_loader.sampler.indices))
    test_indices: list[int] = []
    for loader in test_loaders:
        test_indices.extend(int(index) for index in loader.sampler.indices)
    test_ids, test_counts = ids_for_indices(merged, test_indices)
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("train/development/evaluation parcel IDs overlap")
    if train_ids | val_ids | test_ids != {
        parcel_id(str(pid)) for pid in merged.pid[: len(merged.pid) // 2]
    }:
        raise ValueError("split does not cover the complete parcel-ID universe")
    for role, counts in (
        ("train", train_counts),
        ("development", val_counts),
        ("evaluation", test_counts),
    ):
        if set(counts.values()) != {len(YEARS)}:
            raise ValueError(f"{role} is not paired across {len(YEARS)} years")
    return {
        "split_seed": 1,
        "roles": {
            "train_folds": [0, 1, 2],
            "development_fold": 3,
            "evaluation_fold": 4,
        },
        "years_constructed": list(YEARS),
        "target_2020_constructed": False,
        "partitions": {
            "train": {"n_fields": len(train_ids), "field_ids_sha256": hash_ids(train_ids)},
            "development": {
                "n_fields": len(val_ids),
                "field_ids_sha256": hash_ids(val_ids),
            },
            "evaluation": {
                "n_fields": len(test_ids),
                "field_ids_sha256": hash_ids(test_ids),
            },
        },
    }


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def recursive_to_device(value, device: torch.device):
    if isinstance(value, str):
        return value
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: recursive_to_device(item, device) for key, item in value.items()}
    return [recursive_to_device(item, device) for item in value]


def epoch_pass(model, loader, criterion, device, miou_fn, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    batch_count = 0
    correct = 0
    example_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for data, labels in loader:
            inputs = recursive_to_device(data, device)
            labels = labels.to(device).long()
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            predictions = logits.detach().argmax(dim=1)
            loss_sum += float(loss.detach().item())
            batch_count += 1
            correct += int((predictions == labels).sum().item())
            example_count += int(labels.numel())
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
    prefix = "train" if training else "val"
    return {
        f"{prefix}_loss": loss_sum / max(batch_count, 1),
        f"{prefix}_accuracy": 100.0 * correct / max(example_count, 1),
        f"{prefix}_IoU": float(miou_fn(y_true, y_pred, n_classes=20)),
        f"{prefix}_examples": example_count,
        f"{prefix}_batches": batch_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expert", choices=("current", "history"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--display-step", type=int, default=100)
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="Resume an interrupted run from last.pt without changing its split.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.resume_incomplete:
        raise FileExistsError(f"refusing to overwrite output directory: {args.output}")
    if args.resume_incomplete and not args.output.is_dir():
        raise FileNotFoundError(f"resume output directory is missing: {args.output}")
    if "2020" in str(args.output):
        raise ValueError("training output path must not imply a 2020 endpoint")
    args.output.mkdir(parents=True, exist_ok=args.resume_incomplete)

    sys.path.insert(0, str(args.source))
    from dataset import PixelSetData  # pylint: disable=import-error,import-outside-toplevel
    from learning.focal_loss import (
        FocalLoss,  # pylint: disable=import-error,import-outside-toplevel
    )
    from learning.loader import get_loaders  # pylint: disable=import-error,import-outside-toplevel
    from learning.metrics import mIou  # pylint: disable=import-error,import-outside-toplevel
    from learning.weight_init import (
        weight_init,  # pylint: disable=import-error,import-outside-toplevel
    )
    from models.stclassifier import PseLTae  # pylint: disable=import-error,import-outside-toplevel

    template_name = "Mmixed" if args.expert == "current" else "Mdec"
    template_path = args.source / "models_saved" / template_name / "conf.json"
    config = json.loads(template_path.read_text(encoding="utf-8"))
    config.update(
        {
            "dataset_folder": str(args.dataset_root),
            "year": list(YEARS),
            "res_dir": str(args.output),
            "num_workers": args.num_workers,
            "rdm_seed": args.seed,
            "device": args.device,
            "display_step": args.display_step,
            "preload": False,
            "save_pred": False,
            "test_mode": False,
            "kfold": 5,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": 0.001,
            "tempfeat": 0 if args.expert == "current" else 1,
        }
    )
    config["mlp4"] = list(config["mlp4"])
    config["mlp4"][0] = 128 if args.expert == "current" else 148
    config["protocol"] = {
        "split_seed": 1,
        "model_seed": args.seed,
        "expert": args.expert,
        "target_2020_read": False,
    }

    with (args.dataset_root / "normvals_tot.pkl").open("rb") as handle:
        norm = pickle.load(handle)
    datasets = [
        PixelSetData(
            str(args.dataset_root),
            labels=year,
            npixel=config["npixel"],
            norm=norm,
            extra_feature="geomfeat" if config["geomfeat"] else None,
            extra_feature_temp=config["tempfeat"],
            year=year,
            years_list=list(YEARS),
            num_classes=config["num_classes"],
            lms=config["lms"],
            return_id=True,
        )
        for year in YEARS
    ]

    np.random.seed(1)
    loaders, merged = get_loaders(datasets, 5, config)
    train_loader, val_loader, test_loaders = loaders[4]
    split_manifest = validate_split(train_loader, val_loader, test_loaders, merged)
    split_manifest["provenance"] = {
        "labels_sha256": sha256_file(args.dataset_root / "META" / "labels.json"),
        "dates_sha256": sha256_file(args.dataset_root / "META" / "dates.json"),
        "geomfeat_sha256": sha256_file(args.dataset_root / "META" / "geomfeat.json"),
        "normalizer_sha256": sha256_file(args.dataset_root / "normvals_tot.pkl"),
        "template_config_sha256": sha256_file(template_path),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    if args.resume_incomplete:
        existing_split = json.loads(
            (args.output / "split_manifest.json").read_text(encoding="utf-8")
        )
        if existing_split["partitions"] != split_manifest["partitions"]:
            raise ValueError("resume split differs from the original run")
        existing_config = json.loads(
            (args.output / "config.json").read_text(encoding="utf-8")
        )
        for key in (
            "year",
            "rdm_seed",
            "batch_size",
            "lr",
            "tempfeat",
            "input_dim",
            "mlp1",
            "mlp2",
            "mlp3",
            "mlp4",
        ):
            if existing_config[key] != config[key]:
                raise ValueError(f"resume scientific config differs for {key}")
    else:
        atomic_json(args.output / "split_manifest.json", split_manifest)
        atomic_json(args.output / "config.json", config)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model_config = {
        "input_dim": config["input_dim"],
        "mlp1": config["mlp1"],
        "pooling": config["pooling"],
        "mlp2": config["mlp2"],
        "n_head": config["n_head"],
        "d_k": config["d_k"],
        "mlp3": config["mlp3"],
        "dropout": config["dropout"],
        "T": config["T"],
        "len_max_seq": config["lms"],
        "mlp4": config["mlp4"],
        "d_model": config["d_model"],
        "with_extra": bool(config["geomfeat"]),
        "extra_size": 4,
        "with_temp_feat": bool(config["tempfeat"]),
    }
    model = PseLTae(**model_config)
    model.apply(weight_init)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    criterion = FocalLoss(config["gamma"])

    best_iou = float("-inf")
    log: dict[str, object] = {}
    start_epoch = 1
    resumed_from_epoch = None
    if args.resume_incomplete:
        last_payload = torch.load(
            args.output / "last.pt", map_location=device, weights_only=False
        )
        resumed_from_epoch = int(last_payload["epoch"])
        if resumed_from_epoch >= args.epochs:
            raise ValueError("last checkpoint already reached the requested epoch count")
        model.load_state_dict(last_payload["state_dict"])
        optimizer.load_state_dict(last_payload["optimizer"])
        log = json.loads((args.output / "train_log.json").read_text(encoding="utf-8"))
        log[str(resumed_from_epoch)] = last_payload["metrics"]
        atomic_json(args.output / "train_log.json", log)
        best_payload = torch.load(
            args.output / "best.pt", map_location="cpu", weights_only=False
        )
        best_iou = float(best_payload["metrics"]["val_IoU"])
        start_epoch = resumed_from_epoch + 1
    run_started = time.monotonic()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        print(f"EPOCH {epoch}/{args.epochs}", flush=True)
        train_metrics = epoch_pass(
            model, train_loader, criterion, device, mIou, optimizer=optimizer
        )
        val_metrics = epoch_pass(model, val_loader, criterion, device, mIou)
        elapsed = time.monotonic() - epoch_started
        metrics = {**train_metrics, **val_metrics, "epoch_seconds": elapsed}
        log[str(epoch)] = metrics
        payload = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metrics": metrics,
            "model_config": model_config,
        }
        torch.save(payload, args.output / "last.pt")
        if float(val_metrics["val_IoU"]) >= best_iou:
            best_iou = float(val_metrics["val_IoU"])
            torch.save(payload, args.output / "best.pt")
        atomic_json(args.output / "train_log.json", log)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "epoch_seconds": elapsed,
                    "val_IoU": float(val_metrics["val_IoU"]),
                    "best_val_IoU": best_iou,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    runtime = {
        "epochs": args.epochs,
        "total_seconds": float(
            sum(float(row["epoch_seconds"]) for row in log.values())
        ),
        "resume_wall_seconds": time.monotonic() - run_started,
        "resumed_from_epoch": resumed_from_epoch,
        "resume_rng_policy": (
            None
            if resumed_from_epoch is None
            else "model_and_optimizer_restored; loader RNG deterministically reinitialized"
        ),
        "best_val_IoU": best_iou,
        "target_2020_read": False,
    }
    atomic_json(args.output / "runtime.json", runtime)
    print(json.dumps(runtime, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
