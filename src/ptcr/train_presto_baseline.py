"""Fine-tune the official pretrained Presto encoder on EuroCropsML."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ptcr.models import PrestoCropClassifier
from ptcr.packed_data import build_scenario
from ptcr.presto_data import MONTH_ENDS, PackedPrestoDataset


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prefix_mask(mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "full":
        return mask
    if mode != "random_month":
        raise ValueError(mode)
    cutoffs = torch.randint(12, (len(mask),), device=mask.device)
    future = torch.arange(12, device=mask.device)[None, :] > cutoffs[:, None]
    return mask | future[:, :, None]


def _metrics(confusion: torch.Tensor) -> dict[str, float | int]:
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
        "macro_f1": float(f1[present].mean().cpu()),
        "classes_present": int(present.sum().cpu()),
        "samples": int(matrix.sum().cpu()),
    }


@torch.no_grad()
def _evaluate(
    model: PrestoCropClassifier,
    loader: DataLoader,
    classes: int,
    cutoff_month: int,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    confusion = torch.zeros((classes, classes), dtype=torch.long, device=device)
    loss_sum = torch.zeros(1, dtype=torch.float64, device=device)
    count = 0
    for inputs, mask, centers, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        mask[:, cutoff_month + 1 :] = True
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inputs, mask, centers)
            loss = nn.functional.cross_entropy(logits, labels, reduction="sum")
        predictions = logits.argmax(dim=1)
        bins = torch.bincount(labels * classes + predictions, minlength=classes * classes)
        confusion += bins.reshape(classes, classes)
        loss_sum += loss.double()
        count += labels.numel()
    result = _metrics(confusion)
    result["loss"] = float((loss_sum / max(count, 1)).cpu())
    result["cutoff_day"] = int(MONTH_ENDS[cutoff_month])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eurocrops-ssl-source", type=Path, required=True)
    parser.add_argument("--eurocropsml-source", type=Path, required=True)
    parser.add_argument("--pretrained-weights", type=Path, required=True)
    parser.add_argument("--presto-cache-root", type=Path)
    parser.add_argument("--scenario", choices=["closed79", "open_source"], default="closed79")
    parser.add_argument("--train-prefix", choices=["full", "random_month"], default="random_month")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()

    _seed_everything(args.seed)
    device = torch.device("cuda:0")
    scenario = build_scenario(args.scenario, args.source_split, args.target_split)
    train_dataset = PackedPrestoDataset(
        args.packed_root, scenario.train_files, scenario.classes, args.presto_cache_root
    )
    validation_dataset = PackedPrestoDataset(
        args.packed_root, scenario.validation_files, scenario.classes, args.presto_cache_root
    )
    test_dataset = PackedPrestoDataset(
        args.packed_root, scenario.test_files, scenario.classes, args.presto_cache_root
    )
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    model = PrestoCropClassifier(
        len(scenario.classes),
        args.eurocrops_ssl_source,
        args.eurocropsml_source,
        args.pretrained_weights,
        args.freeze_encoder,
    ).to(device)
    groups = [{"params": model.head.parameters(), "lr": args.head_learning_rate}]
    if not args.freeze_encoder:
        groups.append({"params": model.encoder.parameters(), "lr": args.encoder_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "packed_root": str(args.packed_root),
        "source_split": str(args.source_split),
        "target_split": str(args.target_split),
        "output": str(args.output),
        "eurocrops_ssl_source": str(args.eurocrops_ssl_source),
        "eurocropsml_source": str(args.eurocropsml_source),
        "pretrained_weights": str(args.pretrained_weights),
        "presto_cache_root": str(args.presto_cache_root) if args.presto_cache_root else None,
        "pretrained_sha256": _sha256(args.pretrained_weights),
        "classes": scenario.classes,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "test_samples": len(test_dataset),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_f1 = -math.inf
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        count = 0
        started = time.time()
        for inputs, mask, centers, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            mask = _prefix_mask(mask.to(device, non_blocking=True), args.train_prefix)
            centers = centers.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs, mask, centers)
                loss = nn.functional.cross_entropy(
                    logits, labels, label_smoothing=args.label_smoothing
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
        scheduler.step()
        validation = _evaluate(model, validation_loader, len(scenario.classes), 11, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / count,
            "validation": validation,
            "learning_rates": scheduler.get_last_lr(),
            "seconds": time.time() - started,
        }
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if validation["macro_f1"] > best_f1:
            best_f1 = float(validation["macro_f1"])
            stale = 0
            torch.save(
                {"model": model.state_dict(), "classes": scenario.classes, "epoch": epoch + 1},
                args.output / "best.pt",
            )
        else:
            stale += 1
        if stale >= args.patience:
            break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    prefix_metrics: dict[str, object] = {"validation": {}, "target_test": {}}
    for month, cutoff in enumerate(MONTH_ENDS):
        prefix_metrics["validation"][str(int(cutoff))] = _evaluate(  # type: ignore[index]
            model, validation_loader, len(scenario.classes), month, device
        )
        prefix_metrics["target_test"][str(int(cutoff))] = _evaluate(  # type: ignore[index]
            model, test_loader, len(scenario.classes), month, device
        )
    (args.output / "prefix_metrics.json").write_text(
        json.dumps(prefix_metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "complete", "best_epoch": checkpoint["epoch"]}), flush=True)


if __name__ == "__main__":
    main()
