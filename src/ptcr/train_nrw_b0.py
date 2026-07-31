#!/usr/bin/env python3
"""Train a frozen compact causal GRU posterior producer for NRW B0."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .nrw_b0_utils import git_commit, sha256_file


class CompactGRU(nn.Module):
    def __init__(self, input_dim: int, classes: int, hidden_dim: int = 64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(inputs)
        return self.head(hidden)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def feature_tensor(packed: dict, arm: str) -> tuple[np.ndarray, list[int], list[str]]:
    s2 = packed["s2"].astype(np.float32)
    if arm == "s2":
        return s2, list(range(10)), [f"S2_{idx}" for idx in range(10)] + ["S2_present"]
    s1 = packed["s1"].astype(np.float32)
    combined = np.concatenate([s2, s1], axis=-1)
    continuous = list(range(10)) + list(range(11, 19))
    names = ([f"S2_{idx}" for idx in range(10)] + ["S2_present"]
             + [f"S1_value_{idx}" for idx in range(8)]
             + [f"S1_present_{idx}" for idx in range(4)])
    return combined, continuous, names


def normalize_train_only(features: np.ndarray, train_parcels: np.ndarray,
                         continuous: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat_train = features[train_parcels].reshape(-1, features.shape[-1])
    mean = np.zeros(features.shape[-1], dtype=np.float32)
    std = np.ones(features.shape[-1], dtype=np.float32)
    for index in continuous:
        values = flat_train[:, index]
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise AssertionError(f"No backbone-train observations for feature {index}")
        mean[index] = finite.mean(dtype=np.float64)
        std[index] = max(float(finite.std(dtype=np.float64)), 1e-6)
    normalized = features.copy()
    normalized[..., continuous] = (
        normalized[..., continuous] - mean[continuous]) / std[continuous]
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    return normalized, mean, std


def internal_validation_blocks(blocks: np.ndarray, roles: np.ndarray) -> set[str]:
    train_blocks = sorted(set(blocks[roles == "train"].tolist()))
    if len(train_blocks) != 35:
        raise AssertionError(f"Expected 35 backbone-train blocks, got {len(train_blocks)}")
    return set(train_blocks[::5])  # seven spatial blocks, frozen before training


def _loader(x: np.ndarray, y: np.ndarray, indices: np.ndarray, batch_size: int,
            seed: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x[indices]), torch.from_numpy(y[indices]))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator if shuffle else None, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def _mean_nll(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = count = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), labels[:, None].expand(-1, logits.shape[1]).reshape(-1),
                reduction="sum")
            total += float(loss.item())
            count += labels.numel() * logits.shape[1]
    return total / count


def train_epoch(model: nn.Module, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train()
    total = count = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        targets = labels[:, None].expand(-1, logits.shape[1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.item()) * labels.numel() * logits.shape[1]
        count += labels.numel() * logits.shape[1]
    return total / count


def infer(model: nn.Module, features: np.ndarray, device: torch.device,
          batch_size: int = 1024) -> np.ndarray:
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            inputs = torch.from_numpy(features[start:start + batch_size]).to(device)
            output.append(model(inputs).cpu().numpy().astype(np.float32))
    return np.concatenate(output, axis=0)


def run(args) -> None:
    set_seed(args.seed)
    packed_npz = np.load(args.packed, allow_pickle=False)
    packed = {key: packed_npz[key] for key in packed_npz.files}
    features_parcel, continuous, feature_names = feature_tensor(packed, args.arm)
    train_parcels = packed["roles"] == "train"
    features_parcel, mean, std = normalize_train_only(
        features_parcel, train_parcels, continuous)
    # Flatten parcel x year; parcel role/block is shared across all years.
    n_parcels, n_years, cutoffs, input_dim = features_parcel.shape
    features = features_parcel.reshape(n_parcels * n_years, cutoffs, input_dim)
    labels = packed["labels"].reshape(-1).astype(np.int64)
    sample_roles = np.repeat(packed["roles"], n_years)
    sample_blocks = np.repeat(packed["blocks"], n_years)
    val_blocks = internal_validation_blocks(packed["blocks"], packed["roles"])
    fit_indices = np.flatnonzero((sample_roles == "train") &
                                 ~np.isin(sample_blocks, list(val_blocks)))
    val_indices = np.flatnonzero((sample_roles == "train") &
                                 np.isin(sample_blocks, list(val_blocks)))
    all_train_indices = np.flatnonzero(sample_roles == "train")
    classes = int(labels.max()) + 1
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Phase 1: spatial internal validation chooses epoch count only.
    model = CompactGRU(input_dim, classes, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fit_loader = _loader(features, labels, fit_indices, args.batch_size, args.seed, True)
    val_loader = _loader(features, labels, val_indices, args.batch_size, args.seed, False)
    best_state = None
    best_epoch = 0
    best_nll = float("inf")
    stale = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        train_nll = train_epoch(model, fit_loader, optimizer, device)
        val_nll = _mean_nll(model, val_loader, device)
        history.append({"epoch": epoch, "train_nll": train_nll, "internal_val_nll": val_nll})
        print(f"epoch={epoch:03d} train_nll={train_nll:.6f} val_nll={val_nll:.6f}", flush=True)
        if val_nll < best_nll - 1e-5:
            best_nll, best_epoch, stale = val_nll, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("No valid internal-validation checkpoint")

    # Phase 2: reinitialize and fit all 35 backbone-train blocks for the frozen epoch count.
    set_seed(args.seed)
    model = CompactGRU(input_dim, classes, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    all_loader = _loader(features, labels, all_train_indices, args.batch_size, args.seed, True)
    refit_history = []
    for epoch in range(1, best_epoch + 1):
        nll = train_epoch(model, all_loader, optimizer, device)
        refit_history.append({"epoch": epoch, "train_nll": nll})
        print(f"refit_epoch={epoch:03d}/{best_epoch:03d} train_nll={nll:.6f}", flush=True)

    logits = infer(model, features, device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"nrw_b0_{args.kind}_{args.arm}_seed{args.seed}"
    checkpoint = output / f"{stem}.pt"
    torch.save({
        "model_state": model.state_dict(), "input_dim": input_dim, "classes": classes,
        "hidden_dim": args.hidden_dim, "feature_names": feature_names,
        "continuous_indices": continuous, "normalization_mean": mean,
        "normalization_std": std, "seed": args.seed, "arm": args.arm,
        "kind": args.kind, "best_epoch": best_epoch, "temperature": 1.0,
    }, checkpoint)
    logits_path = output / f"{stem}_prefix_logits.npz"
    np.savez_compressed(
        logits_path, logits=logits.astype(np.float16), labels=labels,
        previous_labels=packed["previous_labels"].reshape(-1),
        parcel_ids=np.repeat(packed["ids"], n_years),
        years=np.tile(packed["years"], n_parcels), roles=sample_roles,
        blocks=sample_blocks,
    )
    result = {
        "schema_version": 1, "arm": args.arm, "kind": args.kind, "seed": args.seed,
        "packed": str(args.packed), "packed_sha256": sha256_file(args.packed),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "logits": str(logits_path), "logits_sha256": sha256_file(logits_path),
        "classes": classes, "input_dim": input_dim, "hidden_dim": args.hidden_dim,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs, "patience": args.patience,
        "best_epoch": best_epoch, "best_internal_val_nll": best_nll,
        "internal_validation_blocks": sorted(val_blocks), "temperature": 1.0,
        "temperature_rule": "no post-hoc scaling; T=1 for both sensor arms",
        "history": history, "refit_history": refit_history,
        "code_commit": git_commit(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result_path = output / f"{stem}.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"result": str(result_path), "best_epoch": best_epoch,
                      "checkpoint": str(checkpoint), "logits": str(logits_path)}, indent=2))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--kind", choices=["full", "core"], required=True)
    ap.add_argument("--arm", choices=["s2", "s2s1"], required=True)
    ap.add_argument("--seed", type=int, choices=[0, 7, 42], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
