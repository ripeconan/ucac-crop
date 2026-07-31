"""Source-only CatCrops pilot for Tree First-Passage Representation (TFPR).

This is a development experiment, not a target-domain claim.  It never builds
or reads the target-test dataset.  A frozen, pre-existing source hierarchy is
used by both TFPR and the compute-matched multi-prefix CE control.  Deployment
remains same-tree HSC; TFPR changes only encoder training.
"""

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
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ptcr.catcrops_data import (
    PADDING_DAY,
    PackedCatCropsDataset,
    build_source_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.confusion_tree import load_tree_artifact, tree_fingerprint
from ptcr.first_passage_representation import TreeBranchLayout, first_passage_objective
from ptcr.models import build_leaf_model
from ptcr.train_catcrops_baseline import MONTH_ENDS
from ptcr.tseg import (
    hierarchical_trajectory_metrics,
    monotone_project_tree,
    same_tree_hsc_climbing,
)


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


def _indices_hash(indices: np.ndarray) -> str:
    values = np.sort(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _loader(
    dataset: PackedCatCropsDataset,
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
        collate_fn=collate_catcrops_sequences,
    )


def _verify_split(path: Path, train_indices: np.ndarray, validation_indices: np.ndarray) -> str:
    with np.load(path, allow_pickle=False) as artifact:
        if not np.array_equal(artifact["train"], train_indices):
            raise ValueError("frozen train split differs from the reconstructed protocol")
        if not np.array_equal(artifact["validation"], validation_indices):
            raise ValueError("frozen validation split differs from the reconstructed protocol")
    return _sha256(path)


def pilot_partition(
    validation_indices: np.ndarray,
    *,
    seed: int,
    selection_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < selection_fraction < 1:
        raise ValueError("selection_fraction must lie strictly between zero and one")
    values = np.asarray(validation_indices, dtype=np.int64)
    order = np.random.default_rng(seed).permutation(len(values))
    boundary = int(np.floor(selection_fraction * len(values)))
    if boundary == 0 or boundary == len(values):
        raise ValueError("pilot partition produced an empty subset")
    return values[order[:boundary]], values[order[boundary:]]


def _sample_cutoffs(count: int, device: torch.device) -> torch.Tensor:
    if count < 2 or count > len(MONTH_ENDS):
        raise ValueError("prefixes_per_batch must be in [2, 12]")
    return torch.randperm(len(MONTH_ENDS), device=device)[:count].sort().values


def _forward_prefixes(
    model: nn.Module,
    data: torch.Tensor,
    dates: torch.Tensor,
    cutoff_indices: torch.Tensor,
    device: torch.device,
    context: torch.Tensor | None = None,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for cutoff_index in cutoff_indices.tolist():
        valid = dates.ne(PADDING_DAY) & dates.le(MONTH_ENDS[cutoff_index])
        with _autocast(device):
            if context is None:
                outputs.append(model(data, dates, valid))
            else:
                outputs.append(model(data, dates, valid, context))
    return torch.stack(outputs, dim=1)


@torch.no_grad()
def _infer_prefixes(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    all_cutoffs = torch.arange(len(MONTH_ENDS), device=device)
    for batch in loader:
        data, dates, labels = batch[:3]
        context = batch[3] if len(batch) == 4 else None
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        if context is not None:
            context = context.to(device, non_blocking=True)
        logits = _forward_prefixes(model, data, dates, all_cutoffs, device, context)
        logits_chunks.append(logits.float().cpu().numpy())
        label_chunks.append(labels.numpy())
    return np.concatenate(logits_chunks), np.concatenate(label_chunks)


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    values = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(values)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def _trajectory_for_threshold(hierarchy: Any, posterior: np.ndarray, threshold: float) -> np.ndarray:
    independent = np.stack(
        [
            same_tree_hsc_climbing(hierarchy, posterior[:, cutoff], threshold)
            for cutoff in range(posterior.shape[1])
        ],
        axis=1,
    )
    return monotone_project_tree(hierarchy, independent)


def _trajectory_metrics(
    hierarchy: Any, posterior: np.ndarray, labels: np.ndarray, threshold: float
) -> dict[str, float]:
    trajectory = _trajectory_for_threshold(hierarchy, posterior, threshold)
    metrics = hierarchical_trajectory_metrics(
        hierarchy, trajectory, labels, list(MONTH_ENDS)
    )
    return {
        "threshold": float(threshold),
        "aucst": float(metrics["auc_correct_information_time"]),
        "wrong": float(metrics["mean_wrong_branch_rate"]),
        "final_information": float(metrics["mean_final_info"]),
        "non_root_final": float((trajectory[:, -1] != 0).mean()),
    }


def _select_hsc_threshold(
    hierarchy: Any,
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_limit: float,
) -> tuple[float, list[dict[str, float]]]:
    frontier = [
        _trajectory_metrics(hierarchy, posterior, labels, float(threshold))
        for threshold in np.linspace(0.01, 0.99, 99)
    ]
    feasible = [row for row in frontier if row["wrong"] <= risk_limit + 1e-12]
    if not feasible:
        raise RuntimeError("HSC grid contains no source-feasible threshold")
    selected = max(feasible, key=lambda row: (row["aucst"], -row["wrong"]))
    return float(selected["threshold"]), frontier


def _leaf_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    predictions = np.asarray(logits).argmax(axis=-1)
    per_cutoff = (predictions == labels[:, None]).mean(axis=0)
    return {
        "per_cutoff_accuracy": per_cutoff.tolist(),
        "mean_prefix_accuracy": float(per_cutoff.mean()),
        "final_accuracy": float(per_cutoff[-1]),
    }


@torch.no_grad()
def _margin_metrics(
    layout: TreeBranchLayout,
    posterior: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    values = torch.from_numpy(np.asarray(posterior, dtype=np.float32))
    targets = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    margins, active, _ = layout.cpu().branch_margins(values, targets)
    mask = active[:, None].expand_as(margins)
    selected = margins.masked_select(mask)
    per_parcel_bad = ((margins < 0) & mask).any(dim=(1, 2))
    return {
        "mean_true_minus_sibling_margin": float(selected.mean()),
        "negative_margin_rate": float((selected < 0).float().mean()),
        "any_prefix_wrong_branch_advantage_rate": float(per_parcel_bad.float().mean()),
    }


def _development_result(
    model: nn.Module,
    selection_loader: DataLoader,
    evaluation_loader: DataLoader,
    hierarchy: Any,
    layout: TreeBranchLayout,
    device: torch.device,
    risk_limit: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    selection_logits, selection_labels = _infer_prefixes(model, selection_loader, device)
    evaluation_logits, evaluation_labels = _infer_prefixes(model, evaluation_loader, device)
    selection_posterior = _softmax(selection_logits)
    evaluation_posterior = _softmax(evaluation_logits)
    threshold, frontier = _select_hsc_threshold(
        hierarchy, selection_posterior, selection_labels, risk_limit=risk_limit
    )
    result = {
        "threshold_selection": {
            "risk_limit": risk_limit,
            "selected_threshold": threshold,
            "selected_metrics": _trajectory_metrics(
                hierarchy, selection_posterior, selection_labels, threshold
            ),
            "frontier": frontier,
        },
        "heldout_source_evaluation": {
            "hsc": _trajectory_metrics(
                hierarchy, evaluation_posterior, evaluation_labels, threshold
            ),
            "leaf": _leaf_metrics(evaluation_logits, evaluation_labels),
            "branch_margin": _margin_metrics(layout, evaluation_posterior, evaluation_labels),
        },
    }
    arrays = {
        "selection_logits": selection_logits.astype(np.float32),
        "selection_labels": selection_labels.astype(np.int64),
        "evaluation_logits": evaluation_logits.astype(np.float32),
        "evaluation_labels": evaluation_labels.astype(np.int64),
    }
    return result, arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variant", choices=["multi_prefix_ce", "tfpr", "tfpr_pareto"], required=True
    )
    parser.add_argument("--history", choices=["current_year", "two_year"], default="current_year")
    parser.add_argument("--target-mode", choices=["all", "exclude_same_id"], default="exclude_same_id")
    parser.add_argument("--features", choices=["s2", "s2_cp"], default="s2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--prefixes-per-batch", type=int, default=3)
    parser.add_argument("--first-passage-weight", type=float, default=0.5)
    parser.add_argument("--soft-information-weight", type=float, default=0.25)
    parser.add_argument("--reversal-weight", type=float, default=0.1)
    parser.add_argument("--margin-end", type=float, default=0.15)
    parser.add_argument("--smooth-temperature", type=float, default=0.10)
    parser.add_argument("--source-risk-limit", type=float, default=0.08)
    parser.add_argument("--pilot-split-seed", type=int, default=20260728)
    parser.add_argument("--selection-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    if args.eval_every <= 0 or args.epochs <= 0:
        raise ValueError("epochs and eval_every must be positive")
    _seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    protocol = build_source_catcrops_protocol(
        args.packed_root,
        validation_fraction=0.2,
        seed=args.split_seed,
    )
    split_hash = _verify_split(
        args.split_file, protocol.train_indices, protocol.validation_indices
    )
    selection_indices, evaluation_indices = pilot_partition(
        protocol.validation_indices,
        seed=args.pilot_split_seed,
        selection_fraction=args.selection_fraction,
    )
    hierarchy, tree_metadata = load_tree_artifact(args.tree_artifact)
    if hierarchy.n_classes != len(protocol.classes):
        raise ValueError("tree artifact class count differs from CatCrops protocol")
    artifact_classes = tree_metadata.get("classes")
    if artifact_classes is not None and tuple(int(v) for v in artifact_classes) != tuple(
        protocol.classes
    ):
        raise ValueError("tree artifact class order differs from CatCrops protocol")
    layout = TreeBranchLayout(hierarchy).to(device)

    datasets = {
        "train": PackedCatCropsDataset(
            args.packed_root,
            protocol.train_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
        "selection": PackedCatCropsDataset(
            args.packed_root,
            selection_indices,
            protocol.classes,
            history=args.history,
            features=args.features,
        ),
        "heldout_source": PackedCatCropsDataset(
            args.packed_root,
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
    model = build_leaf_model(
        "transformer",
        input_channels=10 if args.features == "s2" else 11,
        num_classes=len(protocol.classes),
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        feedforward=args.feedforward,
        dropout=args.dropout,
        date_encoding="fourier",
    ).to(device)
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
    config = {
        **vars(args),
        "packed_root": str(args.packed_root),
        "split_file": str(args.split_file),
        "tree_artifact": str(args.tree_artifact),
        "output": str(args.output),
        "classes": protocol.classes,
        "split_artifact_sha256": split_hash,
        "tree_artifact_sha256": _sha256(args.tree_artifact),
        "tree_fingerprint": tree_fingerprint(hierarchy),
        "tree_metadata": tree_metadata,
        "train_samples": len(datasets["train"]),
        "selection_samples": len(datasets["selection"]),
        "heldout_source_samples": len(datasets["heldout_source"]),
        "selection_indices_sha256": _indices_hash(selection_indices),
        "heldout_source_indices_sha256": _indices_hash(evaluation_indices),
        "target_data_read": False,
        "claim_status": "source_only_development_pilot",
    }
    (args.output / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    best_score = -math.inf
    best_epoch = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        totals = {
            "loss": 0.0,
            "ce": 0.0,
            "first_passage": 0.0,
            "reversal": 0.0,
            "soft_information": 0.0,
        }
        count = 0
        for data, dates, labels in loaders["train"]:
            data = data.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            cutoff_indices = _sample_cutoffs(args.prefixes_per_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = _forward_prefixes(model, data, dates, cutoff_indices, device)
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels[:, None].expand(-1, logits.shape[1]).reshape(-1),
            )
            fp_value = torch.zeros((), device=device)
            reversal_value = torch.zeros((), device=device)
            soft_information_value = torch.zeros((), device=device)
            if args.variant in {"tfpr", "tfpr_pareto"}:
                cutoff_days = torch.as_tensor(MONTH_ENDS, device=device)[cutoff_indices]
                fp = first_passage_objective(
                    logits.float().softmax(dim=-1),
                    labels,
                    layout,
                    cutoff_fractions=cutoff_days.float() / float(MONTH_ENDS[-1]),
                    margin_end=args.margin_end,
                    smooth_temperature=args.smooth_temperature,
                    reversal_weight=args.reversal_weight,
                )
                fp_value = fp.first_passage
                reversal_value = fp.reversal
                loss = ce + args.first_passage_weight * fp.loss
                soft_information_value = fp.soft_information
                if args.variant == "tfpr_pareto":
                    loss = loss - args.soft_information_weight * fp.soft_information
            else:
                loss = ce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch = len(labels)
            count += batch
            for name, value in (
                ("loss", loss),
                ("ce", ce),
                ("first_passage", fp_value),
                ("reversal", reversal_value),
                ("soft_information", soft_information_value),
            ):
                totals[name] += float(value.detach()) * batch
        scheduler.step()

        record: dict[str, Any] = {
            "epoch": epoch,
            "train": {name: value / max(count, 1) for name, value in totals.items()},
            "learning_rate": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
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
                        "variant": args.variant,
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
            "method": "tree_first_passage_representation",
            "variant": args.variant,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_selection_aucst": best_score,
            "provenance": {
                "checkpoint_sha256": _sha256(args.output / "best.pt"),
                "split_artifact_sha256": split_hash,
                "tree_artifact_sha256": _sha256(args.tree_artifact),
                "selection_indices_sha256": _indices_hash(selection_indices),
                "heldout_source_indices_sha256": _indices_hash(evaluation_indices),
                "target_data_read": False,
            },
        }
    )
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
    (args.output / "completion.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps(completion), flush=True)


if __name__ == "__main__":
    main()
