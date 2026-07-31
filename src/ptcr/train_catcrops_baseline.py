"""Single-GPU CatCrops 2022-to-2023 leaf-classification baselines."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ptcr.catcrops_data import (
    PADDING_DAY,
    CatCropsProtocol,
    PackedCatCropsDataset,
    build_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.models import build_leaf_model

MONTH_ENDS = (30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _valid_mask(dates: torch.Tensor, mode: str, device: torch.device) -> torch.Tensor:
    observed = dates.ne(PADDING_DAY)
    if mode == "full":
        return observed
    if mode == "random_month":
        cutoffs = torch.as_tensor(MONTH_ENDS, device=device)
        selected = cutoffs[torch.randint(len(cutoffs), (len(dates),), device=device)]
        return observed & dates.le(selected[:, None])
    raise ValueError(f"unknown prefix mode: {mode}")


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _metrics(confusion: torch.Tensor) -> dict[str, float | int]:
    matrix = confusion.double()
    true_positive = matrix.diag()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)
    precision = true_positive / predicted.clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = support > 0
    return {
        "accuracy": float((true_positive.sum() / matrix.sum().clamp_min(1)).cpu()),
        "macro_f1": float(f1[present].mean().cpu()) if present.any() else 0.0,
        "classes_present": int(present.sum().cpu()),
        "samples": int(matrix.sum().cpu()),
    }


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    cutoff: int,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)
    loss_sum = 0.0
    count = 0
    for data, dates, labels in loader:
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
        with _autocast(device):
            logits = model(data, dates, valid)
            loss = nn.functional.cross_entropy(logits, labels, reduction="sum")
        predictions = logits.argmax(dim=1)
        bins = torch.bincount(
            labels * num_classes + predictions,
            minlength=num_classes * num_classes,
        )
        confusion += bins.reshape(num_classes, num_classes)
        loss_sum += float(loss)
        count += len(labels)
    result = _metrics(confusion)
    result["loss"] = loss_sum / max(count, 1)
    result["cutoff_day"] = cutoff
    return result


def _loader(dataset: PackedCatCropsDataset, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.workers > 0,
        collate_fn=collate_catcrops_sequences,
    )


def _save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_frozen_split(path: Path, protocol: CatCropsProtocol) -> str:
    expected = {
        "train": protocol.train_indices,
        "validation": protocol.validation_indices,
        "target_test": protocol.test_indices,
    }
    with np.load(path, allow_pickle=False) as artifact:
        if set(artifact.files) != set(expected):
            raise ValueError(f"frozen split has unexpected arrays: {artifact.files}")
        for name, indices in expected.items():
            if not np.array_equal(artifact[name], indices):
                raise ValueError(f"frozen split does not match {protocol.target_mode}: {name}")
    return _sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", choices=["current_year", "two_year"], required=True)
    parser.add_argument("--target-mode", choices=["all", "exclude_same_id"], required=True)
    parser.add_argument("--features", choices=["s2", "s2_cp"], default="s2")
    parser.add_argument("--train-prefix", choices=["full", "random_month"], default="random_month")
    parser.add_argument("--model", choices=["transformer", "tempcnn", "gru"], default="transformer")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed used only to reconstruct and verify the frozen source-year split",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {args.output}")
    _seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    protocol = build_catcrops_protocol(
        args.packed_root,
        validation_fraction=args.validation_fraction,
        seed=args.split_seed,
        target_mode=args.target_mode,
    )
    split_artifact_sha256 = _verify_frozen_split(args.split_file, protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "split_indices.npz",
        train=protocol.train_indices,
        validation=protocol.validation_indices,
        target_test=protocol.test_indices,
    )
    datasets = {
        "train": PackedCatCropsDataset(
            args.packed_root,
            protocol.train_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
        "validation": PackedCatCropsDataset(
            args.packed_root,
            protocol.validation_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
        "target_test": PackedCatCropsDataset(
            args.packed_root,
            protocol.test_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
    }
    loaders = {
        name: _loader(dataset, args, shuffle=name == "train") for name, dataset in datasets.items()
    }
    input_channels = 10 if args.features == "s2" else 11
    model = build_leaf_model(
        model_name=args.model,
        input_channels=input_channels,
        num_classes=len(protocol.classes),
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        feedforward=args.feedforward,
        dropout=args.dropout,
        kernel_size=args.kernel_size,
        date_encoding="fourier",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    config = {
        **vars(args),
        "packed_root": str(args.packed_root),
        "split_file": str(args.split_file),
        "output": str(args.output),
        "classes": protocol.classes,
        "date_encoding": "fourier",
        "split_sha256": protocol.split_sha256,
        "split_artifact_sha256": split_artifact_sha256,
        "train_samples": len(datasets["train"]),
        "validation_samples": len(datasets["validation"]),
        "target_test_samples": len(datasets["target_test"]),
        "train_only_source_strata": protocol.train_only_source_strata,
    }
    _save_json(args.output / "config.json", config)

    best_f1 = -math.inf
    stale_epochs = 0
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        count = 0
        started = time.time()
        for data, dates, labels in loaders["train"]:
            data = data.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            valid = _valid_mask(dates, args.train_prefix, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                logits = model(data, dates, valid)
                loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
        scheduler.step()
        validation = _evaluate(model, loaders["validation"], len(protocol.classes), 364, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(count, 1),
            "validation": validation,
            "learning_rate": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if float(validation["macro_f1"]) > best_f1:
            best_f1 = float(validation["macro_f1"])
            stale_epochs = 0
            torch.save(
                {"model": model.state_dict(), "classes": protocol.classes, "epoch": epoch + 1},
                args.output / "best.pt",
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    prefix_metrics: dict[str, Any] = {"validation": {}, "target_test": {}}
    for cutoff in MONTH_ENDS:
        for split, metrics in prefix_metrics.items():
            metrics[str(cutoff)] = _evaluate(
                model, loaders[split], len(protocol.classes), cutoff, device
            )
    _save_json(args.output / "prefix_metrics.json", prefix_metrics)
    _save_json(
        args.output / "completion.json",
        {
            "best_epoch": int(checkpoint["epoch"]),
            "best_validation_macro_f1": best_f1,
            "checkpoint_sha256": _sha256(args.output / "best.pt"),
            "split_sha256": protocol.split_sha256,
            "split_artifact_sha256": split_artifact_sha256,
            "run_split_artifact_sha256": _sha256(args.output / "split_indices.npz"),
        },
    )
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "best_epoch": checkpoint["epoch"]}), flush=True)


if __name__ == "__main__":
    main()
