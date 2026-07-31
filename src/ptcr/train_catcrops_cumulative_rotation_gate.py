"""Train a causal cumulative gate between stable-prior and rotation experts.

The experts are frozen source-only checkpoints.  A deterministic half of their
selection logits trains the small gate; the other half selects the gate
checkpoint and HSC threshold.  The original held-out source parcels remain
untouched until the final evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptcr.confusion_tree import load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.train_catcrops_first_passage import (
    _leaf_metrics,
    _margin_metrics,
    _select_hsc_threshold,
    _softmax,
    _trajectory_metrics,
)
from ptcr.train_catcrops_positive import _binary_auc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _indices_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(indices, dtype=np.int64)).tobytes()).hexdigest()


def _load_expert(
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    result = json.loads((run_dir / "development_result.json").read_text(encoding="utf-8"))
    logits_file = np.load(run_dir / "source_prefix_logits.npz")
    partition_file = np.load(run_dir / "source_development_partition.npz")
    logits = {name: logits_file[name] for name in logits_file.files}
    partition = {name: partition_file[name] for name in partition_file.files}
    return result, logits, partition


def _entropy(posterior: np.ndarray) -> np.ndarray:
    values = np.asarray(posterior, dtype=np.float32)
    return -(values * np.log(values.clip(1e-8))).sum(axis=-1) / math.log(values.shape[-1])


def _gate_features(
    stable_logits: np.ndarray,
    dynamic_logits: np.ndarray,
    previous: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stable = _softmax(stable_logits)
    dynamic = _softmax(dynamic_logits)
    mixture = 0.5 * (stable + dynamic)
    js = 0.5 * (
        (stable * (np.log(stable.clip(1e-8)) - np.log(mixture.clip(1e-8)))).sum(
            axis=-1
        )
        + (
            dynamic
            * (np.log(dynamic.clip(1e-8)) - np.log(mixture.clip(1e-8)))
        ).sum(axis=-1)
    ) / math.log(2.0)
    previous_index = np.clip(np.asarray(previous, dtype=np.int64) - 1, 0, stable.shape[-1] - 1)
    gather_index = np.broadcast_to(previous_index[:, None, None], (*stable.shape[:2], 1))
    stable_previous = np.take_along_axis(stable, gather_index, axis=-1).squeeze(-1)
    dynamic_previous = np.take_along_axis(dynamic, gather_index, axis=-1).squeeze(-1)
    known = previous > 0
    stable_previous *= known[:, None]
    dynamic_previous *= known[:, None]
    progress = np.linspace(1.0 / stable.shape[1], 1.0, stable.shape[1])
    features = np.stack(
        [
            stable.max(axis=-1),
            dynamic.max(axis=-1),
            _entropy(stable),
            _entropy(dynamic),
            js,
            np.abs(stable - dynamic).sum(axis=-1) / 2.0,
            stable_previous,
            dynamic_previous,
            (stable.argmax(axis=-1) == previous_index[:, None]) * known[:, None],
            (dynamic.argmax(axis=-1) == previous_index[:, None]) * known[:, None],
            np.broadcast_to(progress[None], stable.shape[:2]),
            np.broadcast_to(known[:, None], stable.shape[:2]),
        ],
        axis=-1,
    ).astype(np.float32)
    return features, stable.astype(np.float32), dynamic.astype(np.float32)


class CumulativeRotationGate(nn.Module):
    """Monotone prior-invalidity probability from a causal monthly GRU."""

    def __init__(self, feature_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(feature_dim, hidden, batch_first=True)
        self.hazard = nn.Linear(hidden, 1)
        nn.init.constant_(self.hazard.bias, -5.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.gru(features)
        hazard = F.softplus(self.hazard(encoded).squeeze(-1))
        return 1.0 - torch.exp(-torch.cumsum(hazard, dim=1))


def _mixture(
    gate: nn.Module,
    features: np.ndarray,
    stable: np.ndarray,
    dynamic: np.ndarray,
    device: torch.device,
    *,
    batch_size: int,
    routing_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    gate.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            values = torch.from_numpy(features[start : start + batch_size]).to(device)
            probabilities.append(gate(values).cpu().numpy())
    rotation_probability = np.concatenate(probabilities)
    if routing_mode == "hard":
        routing_weight = (rotation_probability >= 0.5).astype(np.float32)
    elif routing_mode == "soft":
        routing_weight = rotation_probability
    else:
        raise ValueError(f"unknown routing mode: {routing_mode}")
    posterior = (
        (1.0 - routing_weight[..., None]) * stable
        + routing_weight[..., None] * dynamic
    )
    return posterior, rotation_probability


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable-dir", type=Path, required=True)
    parser.add_argument("--dynamic-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--rotation-loss-weight", type=float, default=0.25)
    parser.add_argument("--rotation-positive-weight", type=float, default=3.8)
    parser.add_argument("--risk-limit", type=float, default=0.08)
    parser.add_argument("--gate-train-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=20260728)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--routing-mode", choices=["soft", "hard"], default="soft")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing non-empty output: {args.output}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    stable_result, stable_arrays, stable_partition = _load_expert(args.stable_dir)
    dynamic_result, dynamic_arrays, dynamic_partition = _load_expert(args.dynamic_dir)
    for split in ("selection", "evaluation"):
        if not np.array_equal(
            stable_arrays[f"{split}_labels"], dynamic_arrays[f"{split}_labels"]
        ):
            raise ValueError(f"{split} labels differ between experts")
    for key in ("selection_indices", "heldout_source_indices"):
        if not np.array_equal(stable_partition[key], dynamic_partition[key]):
            raise ValueError(f"{key} differ between experts")

    context = np.load(args.context_root / "context.npy", mmap_mode="r")
    prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    targets: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for split, index_key in (
        ("selection", "selection_indices"),
        ("evaluation", "heldout_source_indices"),
    ):
        split_labels = stable_arrays[f"{split}_labels"].astype(np.int64)
        previous = np.asarray(context[stable_partition[index_key], 0], dtype=np.int64)
        prepared[split] = _gate_features(
            stable_arrays[f"{split}_logits"],
            dynamic_arrays[f"{split}_logits"],
            previous,
        )
        labels[split] = split_labels
        targets[split] = (previous != split_labels + 1).astype(np.float32)

    order = np.random.default_rng(args.split_seed).permutation(len(labels["selection"]))
    boundary = int(args.gate_train_fraction * len(order))
    if boundary <= 0 or boundary >= len(order):
        raise ValueError("gate train fraction produced an empty split")
    train_index, select_index = order[:boundary], order[boundary:]
    features, stable_posterior, dynamic_posterior = prepared["selection"]
    dataset = TensorDataset(
        torch.from_numpy(features[train_index]),
        torch.from_numpy(stable_posterior[train_index]),
        torch.from_numpy(dynamic_posterior[train_index]),
        torch.from_numpy(labels["selection"][train_index]),
        torch.from_numpy(targets["selection"][train_index]),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    gate = CumulativeRotationGate(features.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    hierarchy, _ = load_tree_artifact(args.tree_artifact)
    layout = TreeBranchLayout(hierarchy)

    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "stable_dir": str(args.stable_dir),
        "dynamic_dir": str(args.dynamic_dir),
        "context_root": str(args.context_root),
        "tree_artifact": str(args.tree_artifact),
        "output": str(args.output),
        "gate_train_samples": len(train_index),
        "gate_selection_samples": len(select_index),
        "heldout_source_samples": len(labels["evaluation"]),
        "gate_train_indices_sha256": _indices_hash(
            stable_partition["selection_indices"][train_index]
        ),
        "gate_selection_indices_sha256": _indices_hash(
            stable_partition["selection_indices"][select_index]
        ),
        "target_data_read": False,
    }
    (args.output / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    best_aucst = -math.inf
    best_epoch = -1
    for epoch in range(1, args.epochs + 1):
        gate.train()
        total_loss = 0.0
        count = 0
        for batch in loader:
            batch_features, stable_p, dynamic_p, batch_labels, rotation_target = [
                value.to(device) for value in batch
            ]
            optimizer.zero_grad(set_to_none=True)
            rotation_probability = gate(batch_features)
            mixed = (
                (1.0 - rotation_probability[..., None]) * stable_p
                + rotation_probability[..., None] * dynamic_p
            ).clamp_min(1e-8)
            true_probability = mixed.gather(
                2,
                batch_labels[:, None, None].expand(-1, mixed.shape[1], 1),
            ).squeeze(-1)
            classification_loss = -true_probability.log().mean()
            rotation_target = rotation_target[:, None].expand_as(rotation_probability)
            auxiliary = F.binary_cross_entropy(
                rotation_probability.clamp(1e-6, 1.0 - 1e-6),
                rotation_target,
                reduction="none",
            )
            weights = torch.where(
                rotation_target > 0.5,
                torch.full_like(auxiliary, args.rotation_positive_weight),
                torch.ones_like(auxiliary),
            )
            rotation_loss = (auxiliary * weights).sum() / weights.sum()
            loss = classification_loss + args.rotation_loss_weight * rotation_loss
            loss.backward()
            nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_labels)
            count += len(batch_labels)

        record: dict[str, Any] = {"epoch": epoch, "train_loss": total_loss / count}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            posterior, rotation_probability = _mixture(
                gate,
                features[select_index],
                stable_posterior[select_index],
                dynamic_posterior[select_index],
                device,
                batch_size=args.batch_size,
                routing_mode=args.routing_mode,
            )
            threshold, _ = _select_hsc_threshold(
                hierarchy,
                posterior,
                labels["selection"][select_index],
                risk_limit=args.risk_limit,
            )
            selection = _trajectory_metrics(
                hierarchy,
                posterior,
                labels["selection"][select_index],
                threshold,
            )
            record["gate_selection"] = selection
            record["rotation_auroc"] = _binary_auc(
                rotation_probability[:, -1], targets["selection"][select_index]
            )
            if selection["aucst"] > best_aucst:
                best_aucst = selection["aucst"]
                best_epoch = epoch
                torch.save(gate.state_dict(), args.output / "best.pt")
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    gate.load_state_dict(torch.load(args.output / "best.pt", map_location=device, weights_only=True))
    selection_posterior, _ = _mixture(
        gate,
        features[select_index],
        stable_posterior[select_index],
        dynamic_posterior[select_index],
        device,
        batch_size=args.batch_size,
        routing_mode=args.routing_mode,
    )
    threshold, frontier = _select_hsc_threshold(
        hierarchy,
        selection_posterior,
        labels["selection"][select_index],
        risk_limit=args.risk_limit,
    )
    evaluation_features, evaluation_stable, evaluation_dynamic = prepared["evaluation"]
    evaluation_posterior, evaluation_rotation = _mixture(
        gate,
        evaluation_features,
        evaluation_stable,
        evaluation_dynamic,
        device,
        batch_size=args.batch_size,
        routing_mode=args.routing_mode,
    )
    evaluation_labels = labels["evaluation"]
    evaluation_target = targets["evaluation"].astype(bool)
    predicted_rotation = evaluation_rotation >= 0.5
    result = {
        "method": f"cumulative_prior_invalidity_{args.routing_mode}_routing",
        "model": "cumulative_rotation_gate_moe",
        "history": "two_year",
        "context": "static_routed",
        "features": "s2",
        "seed": args.seed,
        "parameter_count": sum(parameter.numel() for parameter in gate.parameters()),
        "best_epoch": best_epoch,
        "best_gate_selection_aucst": best_aucst,
        "threshold_selection": {
            "risk_limit": args.risk_limit,
            "selected_threshold": threshold,
            "selected_metrics": _trajectory_metrics(
                hierarchy,
                selection_posterior,
                labels["selection"][select_index],
                threshold,
            ),
            "frontier": frontier,
        },
        "heldout_source_evaluation": {
            "hsc": _trajectory_metrics(
                hierarchy, evaluation_posterior, evaluation_labels, threshold
            ),
            "leaf": _leaf_metrics(evaluation_posterior, evaluation_labels),
            "branch_margin": _margin_metrics(
                layout, evaluation_posterior, evaluation_labels
            ),
        },
        "rotation_gate_heldout_source_diagnostic": {
            "rotation_or_unknown_prevalence": float(evaluation_target.mean()),
            "per_cutoff_auroc": [
                _binary_auc(evaluation_rotation[:, index], evaluation_target)
                for index in range(evaluation_rotation.shape[1])
            ],
            "per_cutoff_recall_at_0.5": (
                (predicted_rotation & evaluation_target[:, None]).sum(axis=0)
                / evaluation_target.sum()
            ).tolist(),
            "per_cutoff_false_positive_rate_at_0.5": (
                (predicted_rotation & ~evaluation_target[:, None]).sum(axis=0)
                / (~evaluation_target).sum()
            ).tolist(),
        },
        "expert_results": {
            "stable": stable_result["heldout_source_evaluation"],
            "dynamic": dynamic_result["heldout_source_evaluation"],
        },
        "provenance": {
            "target_data_read": False,
            "stable_result_sha256": _sha256(
                args.stable_dir / "development_result.json"
            ),
            "dynamic_result_sha256": _sha256(
                args.dynamic_dir / "development_result.json"
            ),
            "checkpoint_sha256": _sha256(args.output / "best.pt"),
        },
    }
    (args.output / "development_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    full_selection_posterior, full_selection_rotation = _mixture(
        gate,
        *prepared["selection"],
        device,
        batch_size=args.batch_size,
        routing_mode=args.routing_mode,
    )
    np.savez_compressed(
        args.output / "source_prefix_logits.npz",
        selection_logits=np.log(full_selection_posterior.clip(1e-8)).astype(np.float32),
        selection_labels=labels["selection"],
        evaluation_logits=np.log(evaluation_posterior.clip(1e-8)).astype(np.float32),
        evaluation_labels=evaluation_labels,
        selection_rotation_probability=full_selection_rotation.astype(np.float32),
        evaluation_rotation_probability=evaluation_rotation.astype(np.float32),
    )
    np.savez_compressed(
        args.output / "source_development_partition.npz",
        **stable_partition,
    )
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
