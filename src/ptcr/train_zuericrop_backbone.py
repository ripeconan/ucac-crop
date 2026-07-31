"""Train and evaluate one frozen-fold ZueriCrop segmentation backbone."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ptcr.pack_zuericrop_retained import FROZEN_PROTOCOL_NAME, sha256_file
from ptcr.zuericrop_data import (
    ZueriCropPackDataset,
    build_loader,
    load_pack_metadata,
    parse_channels,
)
from ptcr.zuericrop_metrics import (
    InstanceVoteAccumulator,
    add_confusion,
    metrics_from_confusion,
    rare_class_metrics,
)
from ptcr.zuericrop_models import build_zuericrop_model

TIERS = ("coarse", "middle", "fine")
LOSS_WEIGHTS = {"coarse": 0.2, "middle": 0.3, "fine": 1.0}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def git_state() -> dict[str, Any]:
    frozen = os.environ.get("PTCR_CODE_COMMIT", "").strip()
    if frozen:
        if len(frozen) != 40 or any(ch not in "0123456789abcdef" for ch in frozen.lower()):
            raise ValueError("PTCR_CODE_COMMIT must be a full 40-character Git SHA")
        return {"commit": frozen.lower(), "dirty": False, "source": "frozen_environment"}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def class_weights(support: np.ndarray) -> torch.Tensor:
    """Square-root inverse frequency, train-only, clipped for stability."""

    counts = np.asarray(support, dtype=np.float64)
    weights = np.zeros_like(counts)
    active = counts > 0
    if active.any():
        frequency = counts[active] / counts[active].sum()
        values = 1.0 / np.sqrt(frequency)
        values /= values.mean()
        values = np.clip(values, 0.25, 4.0)
        weights[active] = values
    return torch.from_numpy(weights.astype(np.float32))


def hierarchy_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    total = outputs["fine"].new_zeros(())
    values: dict[str, float] = {}
    for tier in TIERS:
        target = batch[tier]
        valid = target >= 0
        safe_index = target.clamp_min(0)
        valid &= weights[tier][safe_index] > 0
        if bool(valid.any()):
            target = torch.where(valid, target, torch.full_like(target, -1))
            loss = nn.functional.cross_entropy(
                outputs[tier], target, weight=weights[tier], ignore_index=-1
            )
        else:
            loss = outputs[tier].sum() * 0.0
        total = total + LOSS_WEIGHTS[tier] * loss
        values[tier] = float(loss.detach().item())
    values["total"] = float(total.detach().item())
    return total, values


def train_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    *,
    amp: bool,
    grad_clip: float,
) -> dict[str, float]:
    model.train()
    totals = {tier: 0.0 for tier in (*TIERS, "total")}
    batches = 0
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        targets = {tier: batch[tier].to(device, non_blocking=True) for tier in TIERS}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outputs = model(image)
            loss, values = hierarchy_loss(outputs, targets, weights)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        for key in totals:
            totals[key] += values[key]
        batches += 1
    if not batches:
        raise RuntimeError("empty training loader")
    return {key: value / batches for key, value in totals.items()}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    class_counts: dict[str, int],
    class_names: dict[str, list[str]],
    train_support: dict[str, np.ndarray],
    *,
    amp: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    confusion = {
        tier: np.zeros((class_counts[tier], class_counts[tier]), dtype=np.int64)
        for tier in TIERS
    }
    instances = {
        tier: InstanceVoteAccumulator(class_counts[tier]) for tier in TIERS
    }
    loss_total = 0.0
    batches = 0
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        targets_device = {tier: batch[tier].to(device, non_blocking=True) for tier in TIERS}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outputs = model(image)
            loss, _ = hierarchy_loss(outputs, targets_device, weights)
        loss_total += float(loss.item())
        batches += 1
        instance_mask = batch["instance"].numpy()
        for tier in TIERS:
            truth = batch[tier].numpy()
            prediction = outputs[tier].argmax(dim=1).cpu().numpy()
            add_confusion(confusion[tier], truth, prediction)
            instances[tier].update(truth, prediction, instance_mask)
    if not batches:
        raise RuntimeError("empty evaluation loader")
    result: dict[str, Any] = {"loss": loss_total / batches, "tiers": {}}
    arrays: dict[str, np.ndarray] = {}
    fine_target_ties = instances["fine"].target_tie_ids()
    for tier in TIERS:
        pixel = metrics_from_confusion(confusion[tier])
        instance_confusion, instance_audit = instances[tier].result(
            exclude_target_ids=fine_target_ties
        )
        instance_metrics = metrics_from_confusion(instance_confusion)
        tier_result: dict[str, Any] = {
            "class_names": class_names[tier],
            "pixel_weighted": pixel,
            "instance_weighted": instance_metrics,
            "instances": int(instance_confusion.sum()),
            "instance_target_audit": instance_audit,
            "fine_target_ties_excluded_across_all_tiers": len(fine_target_ties),
        }
        if tier == "fine":
            tier_result["rare_classes"] = rare_class_metrics(
                pixel, train_support[tier], class_names[tier]
            )
        result["tiers"][tier] = tier_result
        arrays[f"{tier}_pixel_confusion"] = confusion[tier]
        arrays[f"{tier}_instance_confusion"] = instance_confusion
    return result, arrays


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    output_dir = Path(args.output)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"refusing a non-empty run directory (use a fresh path): {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    success_path = output_dir / "_SUCCESS"
    if success_path.exists():
        raise FileExistsError(f"formal run is already complete: {success_path}")
    channels = parse_channels(args.channels)
    pack_path = Path(args.pack)
    pack_meta = load_pack_metadata(pack_path)
    datasets = {
        role: ZueriCropPackDataset(
            pack_path,
            role,  # type: ignore[arg-type]
            test_fold=args.fold,
            channels=channels,
            time_stride=args.time_stride,
            augment=role == "train",
            require_frozen_protocol=not args.allow_nonfrozen_pack,
        )
        for role in ("train", "validation", "test")
    }
    isolation = datasets["train"].isolation_audit
    if any(dataset.isolation_audit != isolation for dataset in datasets.values()):
        raise RuntimeError("role datasets disagree on the leakage audit")
    class_names = datasets["train"].class_names
    class_counts = {tier: len(class_names[tier]) for tier in TIERS}
    train_support = {
        tier: datasets["train"].train_pixel_support(tier) for tier in TIERS
    }
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    amp = bool(args.amp and device.type == "cuda")
    weights = {tier: class_weights(train_support[tier]).to(device) for tier in TIERS}
    model = build_zuericrop_model(
        args.architecture,
        len(channels),
        class_counts,
        fine_to_middle=torch.from_numpy(datasets["train"].fine_to_middle),
        fine_to_coarse=torch.from_numpy(datasets["train"].fine_to_coarse),
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    resume_path_text = str(getattr(args, "resume_checkpoint", "") or "").strip()
    resume_checkpoint: dict[str, Any] | None = None
    resume_path: Path | None = None
    resume_config: dict[str, Any] | None = None
    if resume_path_text:
        resume_path = Path(resume_path_text).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"resume checkpoint does not exist: {resume_path}")
        parent_config_path = resume_path.parent / "config.json"
        if not parent_config_path.is_file():
            raise FileNotFoundError(
                f"resume checkpoint must have a sibling config.json: {parent_config_path}"
            )
        resume_config = json.loads(parent_config_path.read_text(encoding="utf-8"))
        expected = {
            "architecture": args.architecture,
            "fold": args.fold,
            "seed": args.seed,
            "channels": list(channels),
            "time_stride": args.time_stride,
            "hidden_dim": args.hidden_dim,
            "pack_sha256": pack_meta["pack_sha256"],
            "split_sha256": pack_meta["split_sha256"],
        }
        mismatches = {
            key: {"checkpoint_run": resume_config.get(key), "requested": value}
            for key, value in expected.items()
            if resume_config.get(key) != value
        }
        if mismatches:
            raise ValueError(f"resume configuration mismatch: {mismatches}")
        resume_checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        required = {"model_state", "optimizer_state", "epoch", "validation_fine_macro_f1"}
        missing = sorted(required - set(resume_checkpoint))
        if missing:
            raise ValueError(f"resume checkpoint lacks required fields: {missing}")
        if resume_checkpoint.get("architecture") != args.architecture:
            raise ValueError("resume checkpoint architecture does not match the requested model")
        if int(resume_checkpoint.get("hidden_dim", -1)) != args.hidden_dim:
            raise ValueError("resume checkpoint hidden_dim does not match")
        if int(resume_checkpoint.get("input_dim", -1)) != len(channels):
            raise ValueError("resume checkpoint input_dim does not match")
        model.load_state_dict(resume_checkpoint["model_state"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        restored_group = optimizer.param_groups[0]
        if not math.isclose(float(restored_group["lr"]), args.lr):
            raise ValueError("resume optimizer learning rate does not match --lr")
        if not math.isclose(float(restored_group["weight_decay"]), args.weight_decay):
            raise ValueError("resume optimizer weight decay does not match --weight-decay")
    loaders = {
        role: build_loader(
            dataset,
            batch_size=args.batch_size,
            workers=args.workers,
            seed=args.seed + {"train": 0, "validation": 1, "test": 2}[role],
            shuffle=role == "train",
        )
        for role, dataset in datasets.items()
    }

    source_files = [
        Path(__file__),
        Path(__file__).with_name("zuericrop_data.py"),
        Path(__file__).with_name("zuericrop_models.py"),
        Path(__file__).with_name("zuericrop_metrics.py"),
    ]
    protocol_name = str(pack_meta["protocol"])
    claim_scope = (
        "crop-dense component-safe pilot; not published-protocol reproduction, "
        "not spatial/geographic cross-validation"
        if protocol_name == FROZEN_PROTOCOL_NAME
        else "purged official-strip protocol; use geographic language only after independent audit"
    )
    config = {
        "schema_version": 1,
        "dataset": "ZueriCrop",
        "protocol": protocol_name,
        "population": pack_meta.get("population"),
        "claim_scope": claim_scope,
        "reproduction_status": (
            "clean-room architecture screen; not a reproduction of the published ms-convSTAR model"
        ),
        "time_axis": (
            "71-step acquisition index after upstream X[0::2]; exact dates unavailable; "
            "future progressive metrics must use normalized acquisition-index AUC"
        ),
        "architecture": args.architecture,
        "fold": args.fold,
        "validation_fold": (args.fold + 1) % 5,
        "train_folds": sorted(set(range(5)) - {args.fold, (args.fold + 1) % 5}),
        "seed": args.seed,
        "channels": list(channels),
        "time_stride": args.time_stride,
        "input_scaling": "raw_int16 * 1e-4 (upstream frozen preprocessing)",
        "hidden_dim": args.hidden_dim,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "amp": amp,
        "loss_weights": LOSS_WEIGHTS,
        "class_weighting": "train-only sqrt inverse frequency, mean-one, clipped [0.25,4]",
        "checkpoint_selection": "validation fine-level pixel macro-F1 only",
        "test_use": "one evaluation after checkpoint selection",
        "resume": (
            {
                "checkpoint": str(resume_path),
                "checkpoint_sha256": sha256_file(resume_path),
                "parent_config_sha256": resume_config["config_sha256"],
                "parent_epoch": int(resume_checkpoint["epoch"]),
                "parent_validation_fine_macro_f1": float(
                    resume_checkpoint["validation_fine_macro_f1"]
                ),
                "semantics": (
                    "warm continuation from validation-best model and optimizer; "
                    "RNG and AMP scaler state were not available in the parent checkpoint"
                ),
            }
            if resume_checkpoint is not None and resume_path is not None and resume_config is not None
            else None
        ),
        "pack": str(pack_path.resolve()),
        "pack_sha256": pack_meta["pack_sha256"],
        "split_sha256": pack_meta["split_sha256"],
        "labels_sha256": pack_meta["labels_sha256"],
        "source_sha256": pack_meta["source_sha256"],
        "instance_semantic_boundary_audit": pack_meta.get(
            "instance_semantic_boundary_audit"
        ),
        "geo_source_audit": pack_meta.get("geo_source_audit"),
        "class_counts": class_counts,
        "train_pixel_support": {tier: values.tolist() for tier, values in train_support.items()},
        "role_isolation": isolation,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "torch_version": torch.__version__,
        "git": git_state(),
        "code_sha256": {path.name: sha256_file(path) for path in source_files},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config["config_sha256"] = hashlib.sha256(config_json.encode()).hexdigest()
    _atomic_json(output_dir / "config.json", config)

    best_score = (
        float(resume_checkpoint["validation_fine_macro_f1"])
        if resume_checkpoint is not None
        else -math.inf
    )
    best_epoch = int(resume_checkpoint["epoch"]) if resume_checkpoint is not None else 0
    start_epoch = best_epoch + 1
    if start_epoch > args.epochs:
        raise ValueError(
            f"--epochs is an absolute maximum and must be >= resume epoch + 1; "
            f"got epochs={args.epochs}, resume_epoch={best_epoch}"
        )
    stale = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = output_dir / "best.pt"
    log_path = output_dir / "epoch_log.jsonl"
    if resume_checkpoint is not None:
        inherited = dict(resume_checkpoint)
        inherited["config_sha256"] = config["config_sha256"]
        temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(inherited, temporary_checkpoint)
        os.replace(temporary_checkpoint, checkpoint_path)
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_started = time.time()
            train_metrics = train_epoch(
                model,
                loaders["train"],
                optimizer,
                scaler,
                device,
                weights,
                amp=amp,
                grad_clip=args.grad_clip,
            )
            validation, _ = evaluate(
                model,
                loaders["validation"],
                device,
                weights,
                class_counts,
                class_names,
                train_support,
                amp=amp,
            )
            score = float(validation["tiers"]["fine"]["pixel_weighted"]["macro_f1"])
            improved = score > best_score + args.min_delta
            row = {
                "epoch": epoch,
                "train": train_metrics,
                "validation_loss": validation["loss"],
                "validation_fine_macro_f1": score,
                "improved": improved,
                "elapsed_seconds": time.time() - epoch_started,
            }
            history.append(row)
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(row, sort_keys=True), flush=True)
            if improved:
                best_score = score
                best_epoch = epoch
                stale = 0
                temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "epoch": epoch,
                        "validation_fine_macro_f1": score,
                        "architecture": args.architecture,
                        "hidden_dim": args.hidden_dim,
                        "input_dim": len(channels),
                        "class_counts": class_counts,
                        "fine_to_middle": datasets["train"].fine_to_middle,
                        "fine_to_coarse": datasets["train"].fine_to_coarse,
                        "config_sha256": config["config_sha256"],
                    },
                    temporary_checkpoint,
                )
                os.replace(temporary_checkpoint, checkpoint_path)
            else:
                stale += 1
                if stale >= args.patience:
                    break
    if best_epoch == 0 or not checkpoint_path.exists():
        raise RuntimeError("training produced no valid checkpoint")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    validation, validation_arrays = evaluate(
        model,
        loaders["validation"],
        device,
        weights,
        class_counts,
        class_names,
        train_support,
        amp=amp,
    )
    # Test is deliberately first read here, after the validation-selected checkpoint is frozen.
    test, test_arrays = evaluate(
        model,
        loaders["test"],
        device,
        weights,
        class_counts,
        class_names,
        train_support,
        amp=amp,
    )
    confusion_path = output_dir / "confusions.npz"
    np.savez_compressed(
        confusion_path,
        **{f"validation_{key}": value for key, value in validation_arrays.items()},
        **{f"test_{key}": value for key, value in test_arrays.items()},
    )
    result = {
        "schema_version": 1,
        "status": "complete",
        "architecture": args.architecture,
        "fold": args.fold,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_fine_macro_f1": best_score,
        "validation": validation,
        "test": test,
        "history": history,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "confusions": str(confusion_path.resolve()),
        "confusions_sha256": sha256_file(confusion_path),
        "config_sha256": config["config_sha256"],
        "elapsed_seconds": time.time() - started,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result_path = output_dir / "result.json"
    _atomic_json(result_path, result)
    success = {
        "result_sha256": sha256_file(result_path),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "confusions_sha256": result["confusions_sha256"],
        "config_sha256": config["config_sha256"],
    }
    success_path.write_text(json.dumps(success, sort_keys=True) + "\n", encoding="utf-8")
    for dataset in datasets.values():
        dataset.close()
    print(json.dumps({"status": "complete", "result": str(result_path), "test": test["tiers"]["fine"]["pixel_weighted"]}, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--pack", required=True)
    argument_parser.add_argument(
        "--architecture",
        choices=(
            "temporal_pool_2d",
            "causal_convgru",
            "hierarchical_multistage_convgru",
        ),
        required=True,
    )
    argument_parser.add_argument("--fold", type=int, choices=range(5), default=0)
    argument_parser.add_argument("--seed", type=int, default=42)
    argument_parser.add_argument("--channels", default="0,1,2,3,4,5,6,7,8")
    argument_parser.add_argument("--time-stride", type=int, default=2)
    argument_parser.add_argument("--hidden-dim", type=int, default=40)
    argument_parser.add_argument("--batch-size", type=int, default=8)
    argument_parser.add_argument("--workers", type=int, default=4)
    argument_parser.add_argument("--epochs", type=int, default=30)
    argument_parser.add_argument("--patience", type=int, default=6)
    argument_parser.add_argument("--min-delta", type=float, default=1e-4)
    argument_parser.add_argument("--lr", type=float, default=1e-3)
    argument_parser.add_argument("--weight-decay", type=float, default=1e-4)
    argument_parser.add_argument("--grad-clip", type=float, default=5.0)
    argument_parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    argument_parser.add_argument("--device", default="")
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument(
        "--resume-checkpoint",
        default="",
        help=(
            "validation-best checkpoint to continue from; --epochs is the absolute final epoch"
        ),
    )
    argument_parser.add_argument(
        "--allow-nonfrozen-pack",
        action="store_true",
        help="engineering smoke/future separately frozen full-population protocol only",
    )
    return argument_parser


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
