"""Source-only directional screen for redesigned CatCrops backbones.

The target-year dataset is never instantiated.  Model checkpoints are selected
on one half of frozen source validation and evaluated once on the other half.
All variants share multi-prefix cross-entropy, so the screen tests architecture
and information rather than another local loss adjustment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ptcr.catcrops_context import (
    PackedCatCropsContextDataset,
    collate_catcrops_context,
)
from ptcr.catcrops_data import PADDING_DAY, build_source_catcrops_protocol
from ptcr.confusion_tree import load_tree_artifact, tree_fingerprint
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.positive_backbones import build_positive_backbone
from ptcr.train_catcrops_baseline import MONTH_ENDS
from ptcr.train_catcrops_first_passage import (
    _development_result,
    _forward_prefixes,
    _indices_hash,
    _select_hsc_threshold,
    _sha256,
    _softmax,
    _trajectory_metrics,
    _verify_split,
    pilot_partition,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _loader(
    dataset: PackedCatCropsContextDataset,
    *,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        collate_fn=collate_catcrops_context,
    )


def _context_statistics(
    context_root: Path, train_indices: np.ndarray
) -> tuple[tuple[float, float], tuple[float, float]]:
    values = np.load(context_root / "context.npy", mmap_mode="r")
    continuous = np.asarray(values[np.asarray(train_indices), 2:4], dtype=np.float64)
    mean = continuous.mean(axis=0)
    std = continuous.std(axis=0)
    return (float(mean[0]), float(mean[1])), (
        max(float(std[0]), 1e-6),
        max(float(std[1]), 1e-6),
    )


def _sample_cutoffs(count: int, device: torch.device) -> torch.Tensor:
    if count < 2 or count > len(MONTH_ENDS):
        raise ValueError("prefixes-per-batch must be in [2, 12]")
    return torch.randperm(len(MONTH_ENDS), device=device)[:count].sort().values


def _parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _binary_auc(scores: np.ndarray, targets: np.ndarray) -> float:
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(targets, dtype=bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return math.nan
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    positive_rank_sum = ranks[labels].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def _counterfactual_prior_loss(
    logits: torch.Tensor,
    masked_prior_logits: torch.Tensor,
    labels: torch.Tensor,
    previous_class: torch.Tensor,
) -> torch.Tensor:
    """Preserve the real-prior fit while strengthening evidence under intervention."""

    prefixes = logits.shape[1]
    expanded_labels = labels[:, None].expand(-1, prefixes)
    factual = F.cross_entropy(logits.flatten(0, 1), expanded_labels.reshape(-1))
    masked = F.cross_entropy(
        masked_prior_logits.flatten(0, 1),
        expanded_labels.reshape(-1),
        reduction="none",
    ).reshape_as(expanded_labels)
    rotation = previous_class.gt(0) & previous_class.ne(labels + 1)
    evidence_weight = 0.25 + 0.75 * rotation.float()
    return factual + (masked * evidence_weight[:, None]).mean()


@torch.no_grad()
def _rotation_gate_diagnostic(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    probability_chunks = []
    target_chunks = []
    known_chunks = []
    for data, dates, labels, context in loader:
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        context_device = context.to(device, non_blocking=True)
        probabilities = []
        for cutoff in MONTH_ENDS:
            valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
            with _autocast(device):
                _, rotation_logit, _ = model.forward_with_auxiliary(
                    data, dates, valid, context_device
                )
            probabilities.append(torch.sigmoid(rotation_logit).float().cpu())
        probability_chunks.append(torch.stack(probabilities, dim=1).numpy())
        previous = context[:, 0].long()
        known_chunks.append(previous.gt(0).numpy())
        target_chunks.append((previous.ne(labels + 1) & previous.gt(0)).numpy())
    probability = np.concatenate(probability_chunks)
    target = np.concatenate(target_chunks)
    known = np.concatenate(known_chunks)
    known_probability = probability[known]
    known_target = target[known]
    predicted = known_probability >= 0.5
    positive = known_target[:, None]
    negative = ~positive
    true_positive_rate = (predicted & positive).sum(axis=0) / positive.sum(axis=0)
    false_positive_rate = (predicted & negative).sum(axis=0) / negative.sum(axis=0)
    result = {
        "known_previous_samples": int(known.sum()),
        "rotation_prevalence": float(known_target.mean()),
        "per_cutoff_auroc": [
            _binary_auc(known_probability[:, index], known_target)
            for index in range(known_probability.shape[1])
        ],
        "per_cutoff_rotation_recall_at_0.5": true_positive_rate.tolist(),
        "per_cutoff_stable_false_positive_rate_at_0.5": false_positive_rate.tolist(),
    }
    return result, {
        "evaluation_rotation_probability": probability.astype(np.float32),
        "evaluation_rotation_target": target.astype(np.bool_),
        "evaluation_rotation_known": known.astype(np.bool_),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=[
            "context_transformer",
            "delta_tree_gru",
            "phase_leaf",
            "phase_tree",
            "conflict_phase_tree",
            "rotation_gate_tree",
            "year_delta_leaf",
            "year_delta_tree",
            "year_delta_transformer",
            "prior_revision_transformer",
            "transition_prior_revision_transformer",
            "phenology_energy_transformer",
            "multiscale_dynamics_transformer",
            "pretrained_eo_fusion_transformer",
            "counterfactual_prior_transformer",
        ],
        required=True,
    )
    parser.add_argument("--context", choices=["none", "static"], required=True)
    parser.add_argument("--history", choices=["current_year", "two_year"], required=True)
    parser.add_argument("--features", choices=["s2", "s2_cp"], default="s2")
    parser.add_argument(
        "--target-mode", choices=["all", "exclude_same_id"], default="exclude_same_id"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--prefixes-per-batch", type=int, default=3)
    parser.add_argument("--source-risk-limit", type=float, default=0.08)
    parser.add_argument("--pilot-split-seed", type=int, default=20260728)
    parser.add_argument("--selection-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eurocrops-ssl-source", type=Path)
    parser.add_argument("--eurocropsml-source", type=Path)
    parser.add_argument("--pretrained-weights", type=Path)
    parser.add_argument("--rotation-loss-weight", type=float, default=0.25)
    parser.add_argument("--rotation-positive-weight", type=float, default=3.8)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    if args.epochs <= 0 or args.eval_every <= 0:
        raise ValueError("epochs and eval-every must be positive")
    _seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    protocol = build_source_catcrops_protocol(
        args.packed_root,
        validation_fraction=0.2,
        seed=args.split_seed,
    )
    split_hash = _verify_split(args.split_file, protocol.train_indices, protocol.validation_indices)
    selection_indices, evaluation_indices = pilot_partition(
        protocol.validation_indices,
        seed=args.pilot_split_seed,
        selection_fraction=args.selection_fraction,
    )
    hierarchy, tree_metadata = load_tree_artifact(args.tree_artifact)
    if hierarchy.n_classes != len(protocol.classes):
        raise ValueError("tree artifact class count differs from CatCrops protocol")
    layout = TreeBranchLayout(hierarchy)
    context_mean, context_std = _context_statistics(args.context_root, protocol.train_indices)

    datasets = {
        "train": PackedCatCropsContextDataset(
            args.packed_root,
            args.context_root,
            protocol.train_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
        "selection": PackedCatCropsContextDataset(
            args.packed_root,
            args.context_root,
            selection_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
        "heldout_source": PackedCatCropsContextDataset(
            args.packed_root,
            args.context_root,
            evaluation_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
    }
    loaders = {
        name: _loader(
            dataset,
            batch_size=args.batch_size,
            workers=args.workers,
            shuffle=name == "train",
            device=device,
        )
        for name, dataset in datasets.items()
    }
    model = build_positive_backbone(
        args.model,
        10 if args.features == "s2" else 11,
        len(protocol.classes),
        layout,
        context_mean,
        context_std,
        use_context=args.context == "static",
        history=args.history,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        feedforward=args.feedforward,
        dropout=args.dropout,
        eurocrops_ssl_source=args.eurocrops_ssl_source,
        eurocropsml_source=args.eurocropsml_source,
        pretrained_weights=args.pretrained_weights,
    ).to(device)
    layout = layout.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "source_development_partition.npz",
        selection_indices=selection_indices,
        heldout_source_indices=evaluation_indices,
    )
    context_manifest_hash = _sha256(args.context_root / "manifest.json")
    config = {
        **vars(args),
        "packed_root": str(args.packed_root),
        "context_root": str(args.context_root),
        "split_file": str(args.split_file),
        "tree_artifact": str(args.tree_artifact),
        "output": str(args.output),
        "classes": protocol.classes,
        "parameter_count": _parameter_count(model),
        "context_continuous_mean_source_train": context_mean,
        "context_continuous_std_source_train": context_std,
        "split_artifact_sha256": split_hash,
        "context_manifest_sha256": context_manifest_hash,
        "tree_artifact_sha256": _sha256(args.tree_artifact),
        "tree_fingerprint": tree_fingerprint(hierarchy),
        "tree_metadata": tree_metadata,
        "train_samples": len(datasets["train"]),
        "selection_samples": len(datasets["selection"]),
        "heldout_source_samples": len(datasets["heldout_source"]),
        "selection_indices_sha256": _indices_hash(selection_indices),
        "heldout_source_indices_sha256": _indices_hash(evaluation_indices),
        "target_data_read": False,
        "claim_status": "source_only_directional_screen",
        "training_objective": (
            "multi_prefix_ce_plus_source_rotation_gate_bce"
            if args.model == "rotation_gate_tree"
            else (
                "factorized_prior_validity_and_replacement_cross_entropy"
                if args.model
                in {
                    "prior_revision_transformer",
                    "transition_prior_revision_transformer",
                }
                else (
                    "paired_counterfactual_previous_crop_intervention"
                    if args.model == "counterfactual_prior_transformer"
                    else "paired_multi_prefix_cross_entropy"
                )
            )
        ),
    }
    if args.pretrained_weights is not None:
        if not args.pretrained_weights.is_file():
            raise FileNotFoundError(args.pretrained_weights)
        config["pretrained_weights_sha256"] = _sha256(args.pretrained_weights)
    (args.output / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    best_score = -math.inf
    best_epoch = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        total_loss = 0.0
        count = 0
        for data, dates, labels, context in loaders["train"]:
            data = data.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            context = context.to(device, non_blocking=True)
            cutoff_indices = _sample_cutoffs(args.prefixes_per_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                if args.model == "rotation_gate_tree":
                    logits_chunks = []
                    rotation_chunks = []
                    known_chunks = []
                    for cutoff_index in cutoff_indices.tolist():
                        valid = dates.ne(PADDING_DAY) & dates.le(MONTH_ENDS[cutoff_index])
                        output, rotation_logit, known_previous = model.forward_with_auxiliary(
                            data, dates, valid, context
                        )
                        logits_chunks.append(output)
                        rotation_chunks.append(rotation_logit)
                        known_chunks.append(known_previous)
                    logits = torch.stack(logits_chunks, dim=1)
                    rotation_logits = torch.stack(rotation_chunks, dim=1)
                    known_mask = torch.stack(known_chunks, dim=1)
                else:
                    logits = _forward_prefixes(model, data, dates, cutoff_indices, device, context)
                if args.model == "counterfactual_prior_transformer":
                    masked_context = context.clone()
                    masked_context[:, 0] = 0
                    masked_prior_logits = _forward_prefixes(
                        model, data, dates, cutoff_indices, device, masked_context
                    )
                    classification_loss = _counterfactual_prior_loss(
                        logits,
                        masked_prior_logits,
                        labels,
                        context[:, 0].long(),
                    )
                else:
                    classification_loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        labels[:, None].expand(-1, logits.shape[1]).reshape(-1),
                    )
                if args.model == "rotation_gate_tree":
                    rotation_target = (
                        context[:, 0].long().ne(labels + 1) & context[:, 0].long().gt(0)
                    ).float()
                    rotation_target = rotation_target[:, None].expand_as(rotation_logits)
                    auxiliary = F.binary_cross_entropy_with_logits(
                        rotation_logits, rotation_target, reduction="none"
                    )
                    positive_weight = torch.where(
                        rotation_target > 0.5,
                        torch.full_like(auxiliary, args.rotation_positive_weight),
                        torch.ones_like(auxiliary),
                    )
                    auxiliary_loss = (auxiliary * positive_weight * known_mask).sum()
                    auxiliary_loss = auxiliary_loss / (
                        positive_weight * known_mask
                    ).sum().clamp_min(1.0)
                    loss = classification_loss + args.rotation_loss_weight * auxiliary_loss
                else:
                    loss = classification_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            count += len(labels)
        scheduler.step()

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": total_loss / max(count, 1),
            "learning_rate": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            # Selection data chooses checkpoint and HSC threshold.  Held-out
            # source evaluation remains untouched until the final checkpoint.
            from ptcr.train_catcrops_first_passage import _infer_prefixes

            selection_logits, selection_labels = _infer_prefixes(
                model, loaders["selection"], device
            )
            selection_posterior = _softmax(selection_logits)
            threshold, _ = _select_hsc_threshold(
                hierarchy,
                selection_posterior,
                selection_labels,
                risk_limit=args.source_risk_limit,
            )
            selection = _trajectory_metrics(
                hierarchy, selection_posterior, selection_labels, threshold
            )
            record["selection"] = selection
            score = selection["aucst"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "classes": protocol.classes,
                        "model_name": args.model,
                        "epoch": epoch,
                    },
                    args.output / "best.pt",
                )
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    result, arrays = _development_result(
        model,
        loaders["selection"],
        loaders["heldout_source"],
        hierarchy,
        layout,
        device,
        args.source_risk_limit,
    )
    result.update(
        {
            "method": "prior_to_hierarchical_phase_evidence_screen",
            "model": args.model,
            "context": args.context,
            "history": args.history,
            "features": args.features,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_selection_aucst": best_score,
            "parameter_count": _parameter_count(model),
            "provenance": {
                "checkpoint_sha256": _sha256(args.output / "best.pt"),
                "split_artifact_sha256": split_hash,
                "context_manifest_sha256": context_manifest_hash,
                "tree_artifact_sha256": _sha256(args.tree_artifact),
                "selection_indices_sha256": _indices_hash(selection_indices),
                "heldout_source_indices_sha256": _indices_hash(evaluation_indices),
                "target_data_read": False,
            },
        }
    )
    if args.model in {
        "rotation_gate_tree",
        "prior_revision_transformer",
        "transition_prior_revision_transformer",
    }:
        gate_result, gate_arrays = _rotation_gate_diagnostic(
            model, loaders["heldout_source"], device
        )
        result["rotation_gate_heldout_source_diagnostic"] = gate_result
        arrays.update(gate_arrays)
    (args.output / "development_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    np.savez_compressed(args.output / "source_prefix_logits.npz", **arrays)
    completion = {
        "status": "complete",
        "best_epoch": best_epoch,
        "checkpoint_sha256": _sha256(args.output / "best.pt"),
        "result_sha256": _sha256(args.output / "development_result.json"),
        "target_data_read": False,
    }
    (args.output / "completion.json").write_text(json.dumps(completion, indent=2), encoding="utf-8")
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps(completion), flush=True)


if __name__ == "__main__":
    main()
