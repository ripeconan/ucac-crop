#!/usr/bin/env python3
"""One-shot quality-aware hierarchical S1/S2 backbone development arm.

This is intentionally not a wider compact GRU.  S2 and orbit-separated S1 are
encoded independently, S1 is gated by observed acquisition masks, and an official
crop-group head supplies tree-consistent coarse evidence to the leaf posterior.
The resulting posterior remains compatible with the frozen HSC/veto evaluator.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluate_nrw_b0 import build_official_hierarchy
from .nrw_b0_utils import git_commit, sha256_file
from .train_nrw_b0 import (
    _loader,
    feature_tensor,
    internal_validation_blocks,
    normalize_train_only,
    set_seed,
)

GROUP_LOSS_WEIGHT = 0.5
GROUP_LOGIT_WEIGHT = 1.0
S2_DIM = 11


class QualityAwareHierarchicalFusionGRU(nn.Module):
    """Separate sensor encoders + acquisition-aware fusion + official group head."""

    def __init__(
        self,
        input_dim: int,
        classes: int,
        class_to_group: torch.Tensor,
        groups: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        if input_dim not in (S2_DIM, 23):
            raise ValueError(f"expected 11 (S2) or 23 (S2+S1) inputs, got {input_dim}")
        self.input_dim = input_dim
        self.classes = classes
        self.groups = groups
        self.hidden_dim = hidden_dim
        self.register_buffer("class_to_group", class_to_group.to(torch.long))
        self.s2_encoder = nn.Sequential(
            nn.Linear(S2_DIM, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        if input_dim == 23:
            self.s1_encoder = nn.Sequential(
                nn.Linear(12, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
            self.s1_gate = nn.Sequential(nn.Linear(5, hidden_dim), nn.Sigmoid())
            fusion_dim = 2 * hidden_dim
        else:
            self.s1_encoder = None
            self.s1_gate = None
            fusion_dim = hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.leaf_head = nn.Linear(hidden_dim, classes)
        self.group_head = nn.Linear(hidden_dim, groups)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s2 = inputs[..., :S2_DIM]
        s2_hidden = self.s2_encoder(s2)
        if self.s1_encoder is not None:
            s1 = inputs[..., S2_DIM:]
            s1_masks = s1[..., 8:12].clamp(0.0, 1.0)
            availability = s1_masks.amax(dim=-1, keepdim=True)
            gate_input = torch.cat([s1_masks, inputs[..., 10:11].clamp(0.0, 1.0)], dim=-1)
            s1_hidden = self.s1_encoder(s1)
            s1_hidden = s1_hidden * self.s1_gate(gate_input) * availability
            fused = self.fusion(torch.cat([s2_hidden, s1_hidden], dim=-1))
        else:
            fused = self.fusion(s2_hidden)
        hidden, _ = self.gru(fused)
        leaf_logits = self.leaf_head(hidden)
        group_logits = self.group_head(hidden)
        group_log_probability = group_logits.log_softmax(dim=-1)
        leaf_logits = leaf_logits + GROUP_LOGIT_WEIGHT * group_log_probability[..., self.class_to_group]
        return leaf_logits, group_logits


def hierarchy_mapping(hierarchy) -> tuple[np.ndarray, int]:
    group_nodes = np.asarray(hierarchy.parent)[np.asarray(hierarchy.leaf_indices)]
    unique = sorted(set(group_nodes.tolist()))
    node_to_group = {node: index for index, node in enumerate(unique)}
    mapping = np.asarray([node_to_group[int(node)] for node in group_nodes], dtype=np.int64)
    return mapping, len(unique)


def _loss(
    leaf_logits: torch.Tensor,
    group_logits: torch.Tensor,
    labels: torch.Tensor,
    class_to_group: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    times = leaf_logits.shape[1]
    leaf_target = labels[:, None].expand(-1, times)
    group_target = class_to_group[labels][:, None].expand(-1, times)
    leaf = nn.functional.cross_entropy(
        leaf_logits.reshape(-1, leaf_logits.shape[-1]), leaf_target.reshape(-1),
        reduction=reduction)
    group = nn.functional.cross_entropy(
        group_logits.reshape(-1, group_logits.shape[-1]), group_target.reshape(-1),
        reduction=reduction)
    return leaf + GROUP_LOSS_WEIGHT * group


def train_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total = count = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        leaf_logits, group_logits = model(inputs)
        loss = _loss(leaf_logits, group_logits, labels, model.class_to_group)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rows = labels.numel() * leaf_logits.shape[1]
        total += float(loss.item()) * rows
        count += rows
    return total / count


@torch.no_grad()
def mean_loss(model, loader, device) -> tuple[float, float]:
    model.eval()
    total_loss = total_leaf = count = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        leaf_logits, group_logits = model(inputs)
        combined = _loss(
            leaf_logits, group_logits, labels, model.class_to_group, reduction="sum")
        target = labels[:, None].expand(-1, leaf_logits.shape[1])
        leaf = nn.functional.cross_entropy(
            leaf_logits.reshape(-1, leaf_logits.shape[-1]), target.reshape(-1), reduction="sum")
        total_loss += float(combined.item())
        total_leaf += float(leaf.item())
        count += labels.numel() * leaf_logits.shape[1]
    return total_loss / count, total_leaf / count


@torch.no_grad()
def infer(model, features: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, len(features), batch_size):
        inputs = torch.from_numpy(features[start:start + batch_size]).to(device)
        logits, _ = model(inputs)
        output.append(logits.cpu().numpy().astype(np.float32))
    return np.concatenate(output, axis=0)


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    packed_npz = np.load(args.packed, allow_pickle=False)
    packed = {key: packed_npz[key] for key in packed_npz.files}
    packed_meta = json.loads(Path(args.packed_meta).read_text(encoding="utf-8"))
    official = json.loads(Path(args.tree).read_text(encoding="utf-8"))
    hierarchy = build_official_hierarchy(packed_meta["class_map"]["tokens"], official)
    class_to_group_np, groups = hierarchy_mapping(hierarchy)
    class_to_group = torch.from_numpy(class_to_group_np)

    features_parcel, continuous, feature_names = feature_tensor(packed, args.arm)
    train_parcels = packed["roles"] == "train"
    features_parcel, mean, std = normalize_train_only(
        features_parcel, train_parcels, continuous)
    n_parcels, n_years, cutoffs, input_dim = features_parcel.shape
    features = features_parcel.reshape(n_parcels * n_years, cutoffs, input_dim)
    labels = packed["labels"].reshape(-1).astype(np.int64)
    sample_roles = np.repeat(packed["roles"], n_years)
    sample_blocks = np.repeat(packed["blocks"], n_years)
    val_blocks = internal_validation_blocks(packed["blocks"], packed["roles"])
    fit_indices = np.flatnonzero((sample_roles == "train") & ~np.isin(sample_blocks, list(val_blocks)))
    val_indices = np.flatnonzero((sample_roles == "train") & np.isin(sample_blocks, list(val_blocks)))
    all_train_indices = np.flatnonzero(sample_roles == "train")
    classes = int(labels.max()) + 1
    if classes != len(class_to_group_np):
        raise AssertionError("class-to-group mapping does not match packed labels")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    def new_model():
        return QualityAwareHierarchicalFusionGRU(
            input_dim, classes, class_to_group, groups, args.hidden_dim).to(device)

    model = new_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fit_loader = _loader(features, labels, fit_indices, args.batch_size, args.seed, True)
    val_loader = _loader(features, labels, val_indices, args.batch_size, args.seed, False)
    best_epoch = 0
    best_loss = float("inf")
    best_leaf_nll = float("inf")
    stale = 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        train_loss = train_epoch(model, fit_loader, optimizer, device)
        val_loss, val_leaf_nll = mean_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "internal_val_loss": val_loss, "internal_val_leaf_nll": val_leaf_nll})
        print(f"epoch={epoch:03d} train={train_loss:.6f} val={val_loss:.6f} leaf={val_leaf_nll:.6f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, best_leaf_nll, best_epoch, stale = val_loss, val_leaf_nll, epoch, 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_epoch <= 0:
        raise RuntimeError("no valid internal-validation epoch")

    set_seed(args.seed)
    model = new_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    all_loader = _loader(features, labels, all_train_indices, args.batch_size, args.seed, True)
    refit_history = []
    for epoch in range(1, best_epoch + 1):
        loss = train_epoch(model, all_loader, optimizer, device)
        refit_history.append({"epoch": epoch, "train_loss": loss})
        print(f"refit={epoch:03d}/{best_epoch:03d} train={loss:.6f}", flush=True)

    logits = infer(model, features, device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"nrw_hvfusion_{args.kind}_{args.arm}_seed{args.seed}"
    checkpoint = output / f"{stem}.pt"
    torch.save({
        "model_state": model.state_dict(), "input_dim": input_dim, "classes": classes,
        "groups": groups, "class_to_group": class_to_group_np,
        "hidden_dim": args.hidden_dim, "feature_names": feature_names,
        "continuous_indices": continuous, "normalization_mean": mean,
        "normalization_std": std, "seed": args.seed, "arm": args.arm,
        "kind": args.kind, "best_epoch": best_epoch,
        "architecture": "quality_aware_hierarchical_fusion_gru",
        "group_loss_weight": GROUP_LOSS_WEIGHT,
        "group_logit_weight": GROUP_LOGIT_WEIGHT,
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
        "schema_version": 1, "architecture": "quality_aware_hierarchical_fusion_gru",
        "arm": args.arm, "kind": args.kind, "seed": args.seed,
        "packed": str(args.packed), "packed_sha256": sha256_file(args.packed),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "logits": str(logits_path), "logits_sha256": sha256_file(logits_path),
        "tree": str(args.tree), "tree_sha256": sha256_file(args.tree),
        "classes": classes, "groups": groups, "input_dim": input_dim,
        "hidden_dim": args.hidden_dim, "group_loss_weight": GROUP_LOSS_WEIGHT,
        "group_logit_weight": GROUP_LOGIT_WEIGHT, "best_epoch": best_epoch,
        "best_internal_val_loss": best_loss, "best_internal_val_leaf_nll": best_leaf_nll,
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
    ap.add_argument("--packed-meta", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--kind", choices=["full", "core"], required=True)
    ap.add_argument("--arm", choices=["s2", "s2s1"], default="s2s1")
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
