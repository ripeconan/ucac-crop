"""Distributed leaf-classification baseline for the PTCR Stage 0 audit."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from ptcr.models import build_leaf_model
from ptcr.packed_data import (
    PackedEuroCropsDataset,
    build_scenario,
    collate_variable_sequences,
)

MONTH_ENDS = (30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364)


class _RemappedLabelsDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Map known leaf indices to one independently trained hierarchy level."""

    def __init__(self, base: Dataset, mapping: np.ndarray) -> None:
        values = np.asarray(mapping)
        if values.ndim != 1 or values.dtype.kind not in "iu" or (values < 0).any():
            raise ValueError("label mapping must be a non-negative integer vector")
        self.base = base
        self.mapping = values.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data, dates, label = self.base[index]
        value = int(label)
        if value >= len(self.mapping):
            raise ValueError("dataset label points outside the base-to-level mapping")
        mapped = -1 if value < 0 else int(self.mapping[value])
        return data, dates, torch.tensor(mapped, dtype=torch.long)


def _distributed() -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        return 0, 1, 0
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def _seed_everything(seed: int, rank: int) -> None:
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


def _limit(values: list[str], maximum: int, seed: int) -> list[str]:
    if maximum <= 0 or len(values) <= maximum:
        return values
    generator = random.Random(seed)
    return generator.sample(values, maximum)


def _make_loaders(
    root: Path,
    scenario: Any,
    rank: int,
    world_size: int,
    batch_size: int,
    workers: int,
    max_train_samples: int,
    max_eval_samples: int,
    seed: int,
    label_mapping: np.ndarray | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, DistributedSampler | None]:
    train_files = _limit(scenario.train_files, max_train_samples, seed)
    validation_files = _limit(scenario.validation_files, max_eval_samples, seed + 1)
    test_files = _limit(scenario.test_files, max_eval_samples, seed + 2)
    train_dataset = PackedEuroCropsDataset(root, train_files, scenario.classes)
    validation_dataset = PackedEuroCropsDataset(root, validation_files, scenario.classes)
    test_dataset = PackedEuroCropsDataset(
        root, test_files, scenario.classes, allow_unknown=scenario.open_target
    )
    if label_mapping is not None:
        train_dataset = _RemappedLabelsDataset(train_dataset, label_mapping)
        validation_dataset = _RemappedLabelsDataset(validation_dataset, label_mapping)
        test_dataset = _RemappedLabelsDataset(test_dataset, label_mapping)
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
        )
        if world_size > 1
        else None
    )
    validation_indices = list(range(rank, len(validation_dataset), world_size))
    test_indices = list(range(rank, len(test_dataset), world_size))
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": workers > 0,
        "collate_fn": collate_variable_sequences,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=False,
        **common,
    )
    validation_loader = DataLoader(Subset(validation_dataset, validation_indices), **common)
    test_loader = DataLoader(Subset(test_dataset, test_indices), **common)
    return train_loader, validation_loader, test_loader, train_sampler


def _valid_mask(dates: torch.Tensor, mode: str, device: torch.device) -> torch.Tensor:
    observed = dates.ge(0)
    if mode == "full":
        return observed
    if mode == "random_month":
        month_ends = torch.tensor(MONTH_ENDS, device=device)
        cutoffs = month_ends[torch.randint(len(MONTH_ENDS), (dates.shape[0],), device=device)]
        return observed & dates.le(cutoffs[:, None])
    raise ValueError(mode)


def _confusion_metrics(confusion: torch.Tensor) -> dict[str, float]:
    matrix = confusion.double()
    true_positive = matrix.diag()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)
    accuracy = true_positive.sum() / matrix.sum().clamp_min(1)
    precision = true_positive / predicted.clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = support > 0
    return {
        "accuracy": float(accuracy.cpu()),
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
    world_size: int,
) -> dict[str, float]:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)
    loss_sum = torch.zeros(1, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.long, device=device)
    total_count = torch.zeros(1, dtype=torch.long, device=device)
    unknown_count = torch.zeros(1, dtype=torch.long, device=device)
    for data, dates, labels in loader:
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        valid = dates.ge(0) & dates.le(cutoff)
        known = labels.ge(0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(data, dates, valid)
            loss = (
                nn.functional.cross_entropy(logits[known], labels[known], reduction="sum")
                if known.any()
                else logits.sum() * 0.0
            )
        predictions = logits[known].argmax(dim=1)
        bins = torch.bincount(
            labels[known] * num_classes + predictions, minlength=num_classes * num_classes
        )
        confusion += bins.reshape(num_classes, num_classes)
        loss_sum += loss.double()
        count += known.sum()
        total_count += labels.numel()
        unknown_count += (~known).sum()
    if world_size > 1:
        dist.all_reduce(confusion)
        dist.all_reduce(loss_sum)
        dist.all_reduce(count)
        dist.all_reduce(total_count)
        dist.all_reduce(unknown_count)
    metrics = _confusion_metrics(confusion)
    metrics["loss"] = float((loss_sum / count.clamp_min(1)).cpu())
    metrics["cutoff_day"] = cutoff
    metrics["total_samples"] = int(total_count.cpu())
    metrics["unknown_label_samples"] = int(unknown_count.cpu())
    return metrics


def _save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scenario", choices=["closed79", "ee_full", "open_source"], default="closed79"
    )
    parser.add_argument("--train-prefix", choices=["full", "random_month"], default="full")
    parser.add_argument(
        "--model", choices=["transformer", "tempcnn", "gru"], default="transformer"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256, help="Per GPU")
    parser.add_argument("--workers", type=int, default=6, help="Per GPU")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument(
        "--label-map",
        type=Path,
        help="Optional frozen base-leaf to hierarchy-level mapping for independent ProHOC heads",
    )
    args = parser.parse_args()

    rank, world_size, local_rank = _distributed()
    device = torch.device(f"cuda:{local_rank}")
    _seed_everything(args.seed, rank)
    scenario = build_scenario(args.scenario, args.source_split, args.target_split)
    output_classes: tuple[str, ...] = scenario.classes
    label_mapping: np.ndarray | None = None
    level_spec: dict[str, Any] | None = None
    if args.label_map is not None:
        level_spec = json.loads(args.label_map.read_text(encoding="utf-8"))
        if tuple(level_spec["base_classes"]) != scenario.classes:
            raise ValueError("label-map base classes do not match the configured scenario")
        output_classes = tuple(str(value) for value in level_spec["level_nodes"])
        label_mapping = np.asarray(level_spec["base_to_level"], dtype=np.int64)
        if label_mapping.shape != (len(scenario.classes),):
            raise ValueError("label-map vector does not match the source leaf space")
        if (label_mapping < 0).any() or (label_mapping >= len(output_classes)).any():
            raise ValueError("label-map vector points outside the hierarchy level")
    train_loader, validation_loader, test_loader, train_sampler = _make_loaders(
        args.packed_root,
        scenario,
        rank,
        world_size,
        args.batch_size,
        args.workers,
        args.max_train_samples,
        args.max_eval_samples,
        args.seed,
        label_mapping,
    )
    model = build_leaf_model(
        model_name=args.model,
        input_channels=12,
        num_classes=len(output_classes),
        d_model=args.d_model,
        heads=args.heads,
        layers=args.layers,
        feedforward=args.feedforward,
        dropout=args.dropout,
        kernel_size=args.kernel_size,
    ).to(device)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        _save_json(
            args.output / "config.json",
            {
                **vars(args),
                "packed_root": str(args.packed_root),
                "source_split": str(args.source_split),
                "target_split": str(args.target_split),
                "output": str(args.output),
                "label_map": str(args.label_map) if args.label_map is not None else None,
                "world_size": world_size,
                "classes": output_classes,
                "base_classes": scenario.classes,
                "prohoc_level_index": level_spec.get("level_index") if level_spec else None,
                "train_samples": len(train_loader.dataset),
                "validation_samples": sum(1 for _ in range(rank, len(validation_loader.dataset), 1))
                if world_size == 1
                else len(scenario.validation_files),
                "test_samples": len(scenario.test_files),
            },
        )

    best_f1 = -math.inf
    stale_epochs = 0
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        epoch_loss = torch.zeros(1, dtype=torch.float64, device=device)
        epoch_count = torch.zeros(1, dtype=torch.long, device=device)
        started = time.time()
        for data, dates, labels in train_loader:
            data = data.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            valid = _valid_mask(dates, args.train_prefix, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(data, dates, valid)
                loss = nn.functional.cross_entropy(
                    logits, labels, label_smoothing=args.label_smoothing
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.detach().double() * labels.numel()
            epoch_count += labels.numel()
        scheduler.step()
        if world_size > 1:
            dist.all_reduce(epoch_loss)
            dist.all_reduce(epoch_count)
        validation = _evaluate(
            model, validation_loader, len(output_classes), 364, device, world_size
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": float((epoch_loss / epoch_count.clamp_min(1)).cpu()),
            "validation": validation,
            "learning_rate": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        if rank == 0:
            with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if validation["macro_f1"] > best_f1:
                best_f1 = validation["macro_f1"]
                stale_epochs = 0
                unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
                torch.save(
                    {
                        "model": unwrapped.state_dict(),
                        "classes": output_classes,
                        "epoch": epoch + 1,
                    },
                    args.output / "best.pt",
                )
            else:
                stale_epochs += 1
        stop = torch.tensor(
            [int(stale_epochs >= args.patience) if rank == 0 else 0], device=device
        )
        if world_size > 1:
            dist.broadcast(stop, src=0)
        if stop.item():
            break

    if world_size > 1:
        dist.barrier()
    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
    unwrapped.load_state_dict(checkpoint["model"])
    prefix_results: dict[str, Any] = {"validation": {}, "target_test": {}}
    for cutoff in MONTH_ENDS:
        prefix_results["validation"][str(cutoff)] = _evaluate(
            model, validation_loader, len(output_classes), cutoff, device, world_size
        )
        prefix_results["target_test"][str(cutoff)] = _evaluate(
            model, test_loader, len(output_classes), cutoff, device, world_size
        )
    if rank == 0:
        _save_json(args.output / "prefix_metrics.json", prefix_results)
        (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "best_epoch": checkpoint["epoch"]}), flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
