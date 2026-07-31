"""Train a compact causal Sentinel-1 posterior producer for the SandboxNL smoke."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptcr.evaluate_nrw_b0 import (
    history_posterior,
    select_history_lambda,
    softmax,
    train_transition_matrix,
)
from ptcr.pack_sandboxnl_flevoland import git_commit, sha256_file
from ptcr.train_nrw_b0 import CompactGRU, set_seed


def transform_features(features: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[int]]:
    values = np.asarray(features, dtype=np.float32).copy()
    continuous = []
    for index, name in enumerate(names):
        if name.startswith("present_"):
            continue
        continuous.append(index)
        if name.startswith(("vv_", "vh_", "CR_", "pix_")):
            finite = np.isfinite(values[..., index])
            if bool((values[..., index][finite] < 0).any()):
                raise AssertionError(f"negative released intensity/count feature: {name}")
            values[..., index][finite] = np.log1p(values[..., index][finite])
    return values, continuous


def normalize_train_only(
    features: np.ndarray,
    train_units: np.ndarray,
    continuous: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flattened = features[train_units].reshape(-1, features.shape[-1])
    mean = np.zeros(features.shape[-1], dtype=np.float32)
    std = np.ones(features.shape[-1], dtype=np.float32)
    for index in continuous:
        finite = flattened[:, index][np.isfinite(flattened[:, index])]
        if not len(finite):
            raise AssertionError(f"feature {index} has no finite train observations")
        mean[index] = finite.mean(dtype=np.float64)
        std[index] = max(float(finite.std(dtype=np.float64)), 1e-6)
    output = features.copy()
    output[..., continuous] = (
        output[..., continuous] - mean[continuous]
    ) / std[continuous]
    output = np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
    return output, mean, std


def class_weights(labels: np.ndarray, indices: np.ndarray, classes: int) -> torch.Tensor:
    support = np.bincount(labels[indices], minlength=classes).astype(np.float64)
    weights = np.zeros(classes, dtype=np.float32)
    active = support > 0
    frequency = support[active] / support[active].sum()
    values = 1.0 / np.sqrt(frequency)
    values /= values.mean()
    weights[active] = np.clip(values, 0.25, 4.0)
    return torch.from_numpy(weights)


def loader(
    features: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features[indices]), torch.from_numpy(labels[indices]))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def mean_nll(
    model: nn.Module,
    batches: DataLoader,
    device: torch.device,
    weights: torch.Tensor,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, labels in batches:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            targets = labels[:, None].expand(-1, logits.shape[1])
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                weight=weights,
                reduction="sum",
            )
            total += float(loss.item())
            count += int(targets.numel())
    return total / count


def train_epoch(
    model: nn.Module,
    batches: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    weights: torch.Tensor,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for inputs, labels in batches:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        targets = labels[:, None].expand(-1, logits.shape[1])
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), weight=weights
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.item()) * targets.numel()
        count += int(targets.numel())
    return total / count


@torch.no_grad()
def infer(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    rows = []
    for start in range(0, len(features), batch_size):
        inputs = torch.from_numpy(features[start : start + batch_size]).to(device)
        rows.append(model(inputs).cpu().numpy().astype(np.float32))
    return np.concatenate(rows, axis=0)


def confusion_metrics(prediction: np.ndarray, labels: np.ndarray, classes: int) -> dict[str, Any]:
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (labels, prediction), 1)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    precision = np.divide(
        true_positive, predicted, out=np.zeros(classes, dtype=np.float64), where=predicted > 0
    )
    recall = np.divide(
        true_positive, support, out=np.zeros(classes, dtype=np.float64), where=support > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(classes, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    active = support > 0
    return {
        "accuracy": float(true_positive.sum() / max(int(support.sum()), 1)),
        "macro_f1": float(f1[active].mean()) if bool(active.any()) else 0.0,
        "supported_classes": int(active.sum()),
    }


def prefix_metrics(posterior: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    classes = posterior.shape[-1]
    rows = []
    for cutoff in range(posterior.shape[1]):
        row = confusion_metrics(posterior[:, cutoff].argmax(axis=-1), labels, classes)
        row["month"] = cutoff + 1
        rows.append(row)
    auc = {
        key: float(np.mean([row[key] for row in rows])) for key in ("accuracy", "macro_f1")
    }
    return {"rows": rows, "mean_monthly": auc}


def choose_internal_validation_blocks(blocks: np.ndarray, roles: np.ndarray) -> set[str]:
    train_blocks = sorted(set(blocks[roles == "train"].tolist()))
    if len(train_blocks) < 10:
        raise AssertionError(f"too few training spatial blocks: {len(train_blocks)}")
    selected = train_blocks[::5]
    if not selected or len(selected) == len(train_blocks):
        raise AssertionError("invalid internal spatial validation partition")
    return set(selected)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    source = np.load(args.pack, allow_pickle=False)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    names = metadata["features"]
    features, continuous = transform_features(source["s1"], names)
    unit_roles = source["roles"]
    features, mean, std = normalize_train_only(features, unit_roles == "train", continuous)
    units, years, cutoffs, input_dim = features.shape
    features = features.reshape(units * years, cutoffs, input_dim)
    labels = source["labels"].reshape(-1).astype(np.int64)
    previous = source["previous_labels"].reshape(-1).astype(np.int64)
    roles = np.repeat(unit_roles, years)
    blocks = np.repeat(source["blocks"], years)
    parcel_ids = np.repeat(source["ids"], years)
    target_years = np.tile(source["years"], units)
    classes = int(max(labels.max(), previous.max())) + 1

    validation_blocks = choose_internal_validation_blocks(source["blocks"], unit_roles)
    fit = np.flatnonzero((roles == "train") & ~np.isin(blocks, list(validation_blocks)))
    validation = np.flatnonzero((roles == "train") & np.isin(blocks, list(validation_blocks)))
    all_train = np.flatnonzero(roles == "train")
    weights_cpu = class_weights(labels, fit, classes)
    device = torch.device(args.device if args.device else "cuda")
    weights = weights_cpu.to(device)

    model = CompactGRU(input_dim, classes, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fit_loader = loader(features, labels, fit, batch_size=args.batch_size, seed=args.seed, shuffle=True)
    validation_loader = loader(
        features, labels, validation, batch_size=args.batch_size, seed=args.seed, shuffle=False
    )
    best_state = None
    best_epoch = 0
    best_nll = float("inf")
    stale = 0
    history = []
    started = time.time()
    for epoch in range(1, args.max_epochs + 1):
        train_loss = train_epoch(model, fit_loader, optimizer, device, weights)
        validation_nll = mean_nll(model, validation_loader, device, weights)
        history.append(
            {"epoch": epoch, "train_weighted_nll": train_loss, "validation_weighted_nll": validation_nll}
        )
        print(
            f"seed={args.seed} epoch={epoch:03d} train={train_loss:.6f} "
            f"spatial_val={validation_nll:.6f}",
            flush=True,
        )
        if validation_nll < best_nll - 1e-5:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_nll = validation_nll
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("no validation-selected checkpoint")

    set_seed(args.seed)
    model = CompactGRU(input_dim, classes, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    refit_weights = class_weights(labels, all_train, classes).to(device)
    train_loader = loader(
        features, labels, all_train, batch_size=args.batch_size, seed=args.seed, shuffle=True
    )
    refit_history = []
    for epoch in range(1, best_epoch + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, refit_weights)
        refit_history.append({"epoch": epoch, "train_weighted_nll": train_loss})
        print(f"seed={args.seed} refit={epoch:03d}/{best_epoch:03d} train={train_loss:.6f}", flush=True)
    logits = infer(model, features, device, args.inference_batch_size)
    current = softmax(logits)
    transition = train_transition_matrix(previous, labels, roles, classes)
    lambda_result = select_history_lambda(current, labels, previous, roles, transition)
    history_posterior_values = history_posterior(
        current, previous, transition, lambda_result["lambda_star"]
    )

    split_results = {}
    for role in ("selection", "evaluation"):
        selected = roles == role
        current_selected = current[selected]
        history_selected = history_posterior_values[selected]
        labels_selected = labels[selected]
        current_prediction = current_selected.argmax(axis=-1)
        history_prediction = history_selected.argmax(axis=-1)
        harm = (history_prediction != labels_selected[:, None]) & (
            current_prediction == labels_selected[:, None]
        )
        oracle = history_selected.copy()
        oracle[harm] = current_selected[harm]
        split_results[role] = {
            "samples": int(selected.sum()),
            "current": prefix_metrics(current_selected, labels_selected),
            "history": prefix_metrics(history_selected, labels_selected),
            "oracle_release": prefix_metrics(oracle, labels_selected),
            "prior_harm_prevalence_per_sample_cutoff": float(harm.mean()),
            "prior_harm_parcel_year_rate": float(harm.any(axis=1).mean()),
            "rotation_rate": float((previous[selected] != labels_selected).mean()),
        }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{args.artifact_prefix}_seed{args.seed}.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dim": input_dim,
            "classes": classes,
            "hidden_dim": args.hidden_dim,
            "feature_names": names,
            "continuous_indices": continuous,
            "normalization_mean": mean,
            "normalization_std": std,
            "seed": args.seed,
            "best_epoch": best_epoch,
        },
        checkpoint,
    )
    logits_path = output / f"{args.artifact_prefix}_seed{args.seed}_prefix_logits.npz"
    np.savez_compressed(
        logits_path,
        logits=logits.astype(np.float16),
        labels=labels,
        previous_labels=previous,
        roles=roles,
        blocks=blocks,
        parcel_ids=parcel_ids,
        years=target_years,
    )
    result = {
        "schema_version": 1,
        "status": metadata["status"],
        "population": metadata["population"],
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_internal_spatial_validation_nll": best_nll,
        "lambda_selection": lambda_result,
        "splits": split_results,
        "train_classes": int((np.bincount(labels[all_train], minlength=classes) > 0).sum()),
        "classes": classes,
        "internal_validation_blocks": sorted(validation_blocks),
        "history": history,
        "refit_history": refit_history,
        "elapsed_seconds": time.time() - started,
        "provenance": {
            "pack": str(Path(args.pack).resolve()),
            "pack_sha256": sha256_file(args.pack),
            "metadata_sha256": sha256_file(args.metadata),
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint),
            "logits": str(logits_path.resolve()),
            "logits_sha256": sha256_file(logits_path),
            "code_commit": git_commit(),
            "code_sha256": sha256_file(Path(__file__)),
            "confirmation_data_read": False,
        },
    }
    result_path = output / f"{args.artifact_prefix}_seed{args.seed}.json"
    _atomic_json(result_path, result)
    _atomic_json(
        output / f"_SUCCESS_seed{args.seed}",
        {
            "result_sha256": sha256_file(result_path),
            "checkpoint_sha256": result["provenance"]["checkpoint_sha256"],
            "logits_sha256": result["provenance"]["logits_sha256"],
        },
    )
    print(json.dumps({"result": str(result_path), "lambda": lambda_result, "splits": split_results}, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--pack", required=True)
    argument_parser.add_argument("--metadata", required=True)
    argument_parser.add_argument("--seed", type=int, choices=(0, 7, 42), required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--artifact-prefix", default="sandboxnl_flevoland_s1")
    argument_parser.add_argument("--hidden-dim", type=int, default=96)
    argument_parser.add_argument("--batch-size", type=int, default=256)
    argument_parser.add_argument("--inference-batch-size", type=int, default=1024)
    argument_parser.add_argument("--lr", type=float, default=1e-3)
    argument_parser.add_argument("--weight-decay", type=float, default=1e-4)
    argument_parser.add_argument("--max-epochs", type=int, default=60)
    argument_parser.add_argument("--patience", type=int, default=8)
    argument_parser.add_argument("--device", default="cuda")
    return argument_parser


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
