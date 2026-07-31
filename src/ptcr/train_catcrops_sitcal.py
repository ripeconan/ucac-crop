"""Train Seed-Invariant Tree Calibration from aligned source-logit environments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ptcr.confusion_tree import build_confusion_tree, save_tree_artifact, tree_fingerprint
from ptcr.eval_occupancy_ltt import _file_sha256
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    hsc_independent_grid,
)

TRAIN_ENVIRONMENTS = [0, 1, 2, 3, 4, 5]
HELDOUT_ENVIRONMENTS = [7, 42]
TREE_WEIGHTS = (0.25, 0.5)
CONSISTENCY_WEIGHTS = (0.1, 0.5, 1.0)
SPLIT_SEED = 314159
TRAIN_FRACTION = 0.8
MODEL_SEED = 2026


class SeedInvariantTreeCalibrator(nn.Module):
    """Identity-initialized shared residual calibrator conditioned on cutoff."""

    def __init__(self, classes: int, cutoffs: int, hidden: int = 64) -> None:
        super().__init__()
        self.classes = classes
        self.cutoffs = cutoffs
        self.log_temperature = nn.Parameter(torch.zeros(cutoffs))
        self.input_layer = nn.Linear(classes + cutoffs, hidden)
        self.output_layer = nn.Linear(hidden, classes)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.shape[-2:] != (self.cutoffs, self.classes):
            raise ValueError("logits must end in [cutoff, class]")
        centered = logits - logits.mean(dim=-1, keepdim=True)
        prefix_shape = logits.shape[:-2]
        cutoff = torch.eye(
            self.cutoffs, device=logits.device, dtype=logits.dtype
        ).view(*((1,) * len(prefix_shape)), self.cutoffs, self.cutoffs)
        cutoff = cutoff.expand(*prefix_shape, self.cutoffs, self.cutoffs)
        features = torch.cat((centered, cutoff), dim=-1)
        residual = self.output_layer(F.gelu(self.input_layer(features)))
        temperature = self.log_temperature.exp().view(
            *((1,) * len(prefix_shape)), self.cutoffs, 1
        )
        return centered / temperature + residual, residual


def source_partition(size: int) -> tuple[np.ndarray, np.ndarray]:
    if size < 2:
        raise ValueError("source population must contain at least two parcels")
    permutation = np.random.default_rng(SPLIT_SEED).permutation(size)
    n_train = int(np.floor(TRAIN_FRACTION * size))
    return permutation[:n_train], permutation[n_train:]


def _softmax(values: np.ndarray) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float32)
    scores = scores - scores.max(axis=-1, keepdims=True)
    exponent = np.exp(scores)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def _load_environments(specifications: list[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for specification in specifications:
        seed_text, separator, path_text = specification.partition("=")
        if not separator:
            raise ValueError(f"environment must be SEED=PATH: {specification}")
        seed = int(seed_text)
        path = Path(path_text)
        if seed in result:
            raise ValueError(f"duplicate environment seed {seed}")
        if not (path / "_SUCCESS").is_file():
            raise ValueError(f"incomplete logit cache: {path}")
        result[seed] = path
    expected = TRAIN_ENVIRONMENTS + HELDOUT_ENVIRONMENTS
    if sorted(result) != sorted(expected):
        raise ValueError(f"expected exactly source environments {expected}")
    return result


def _assert_aligned(paths: dict[int, Path]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    reference_seed = TRAIN_ENVIRONMENTS[0]
    reference_path = paths[reference_seed]
    reference_metadata = json.loads(
        (reference_path / "metadata.json").read_text(encoding="utf-8")
    )
    labels = np.load(reference_path / "validation_labels.npy")
    indices = np.load(reference_path / "validation_indices.npy")
    shape = np.load(reference_path / "validation_logits.npy", mmap_mode="r").shape
    for seed, path in paths.items():
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if int(metadata["seed"]) != seed:
            raise ValueError(f"seed/path mismatch: {path}")
        for key in ("classes", "cutoff_days", "source_train_validation_sha256"):
            if metadata[key] != reference_metadata[key]:
                raise ValueError(f"source environments differ in {key}")
        if not np.array_equal(np.load(path / "validation_labels.npy"), labels):
            raise ValueError("source environment labels are not aligned")
        if not np.array_equal(np.load(path / "validation_indices.npy"), indices):
            raise ValueError("source environment indices are not aligned")
        if np.load(path / "validation_logits.npy", mmap_mode="r").shape != shape:
            raise ValueError("source environment logit shapes differ")
    if shape != (len(labels), 12, len(reference_metadata["classes"])):
        raise ValueError(f"unexpected source logit shape {shape}")
    return labels.astype(np.int64), indices.astype(np.int64), reference_metadata


def _consensus_tree(
    paths: dict[int, Path], labels: np.ndarray, train_idx: np.ndarray
):
    mean_posterior: np.ndarray | None = None
    for seed in TRAIN_ENVIRONMENTS:
        logits = np.load(paths[seed] / "validation_logits.npy", mmap_mode="r")
        posterior = _softmax(logits[train_idx])
        if mean_posterior is None:
            mean_posterior = np.zeros_like(posterior, dtype=np.float32)
        mean_posterior += posterior / len(TRAIN_ENVIRONMENTS)
    if mean_posterior is None:
        raise RuntimeError("failed to build consensus posterior")
    return build_confusion_tree(mean_posterior, labels[train_idx], early_fraction=0.5)


def tree_calibration_objective(
    calibrated_logits: torch.Tensor,
    residual: torch.Tensor,
    labels: torch.Tensor,
    descendants: torch.Tensor,
    *,
    tree_weight: float,
    consistency_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Worst-environment leaf/tree loss plus aligned tree-mass consistency."""

    environments, parcels, cutoffs, classes = calibrated_logits.shape
    probabilities = calibrated_logits.softmax(dim=-1)
    targets = labels[:, None].expand(parcels, cutoffs).reshape(-1)
    leaf_losses = torch.stack(
        [
            F.cross_entropy(calibrated_logits[seed].reshape(-1, classes), targets)
            for seed in range(environments)
        ]
    )
    node_mass = probabilities @ descendants.T
    node_targets = descendants[:, labels].T[:, None, :].expand(
        parcels, cutoffs, descendants.shape[0]
    )
    tree_losses = torch.stack(
        [
            (node_mass[seed, :, :, 1:] - node_targets[:, :, 1:])
            .square()
            .mean()
            for seed in range(environments)
        ]
    )
    consistency = (node_mass - node_mass.mean(dim=0, keepdim=True)).square().mean()
    residual_penalty = residual.square().mean()
    objective = (
        leaf_losses.max()
        + tree_weight * tree_losses.max()
        + consistency_weight * consistency
        + 0.001 * residual_penalty
    )
    metrics = {
        "objective": float(objective.detach()),
        "worst_leaf_nll": float(leaf_losses.max().detach()),
        "worst_tree_brier": float(tree_losses.max().detach()),
        "tree_mass_variance": float(consistency.detach()),
        "residual_l2": float(residual_penalty.detach()),
    }
    return objective, metrics


@torch.no_grad()
def _calibrate_numpy(
    model: SeedInvariantTreeCalibrator,
    values: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float32)
    for start in range(0, len(values), batch_size):
        stop = min(start + batch_size, len(values))
        logits = torch.as_tensor(
            np.asarray(values[start:stop], dtype=np.float32), device=device
        )
        calibrated, _ = model(logits)
        result[start:stop] = calibrated.softmax(dim=-1).cpu().numpy()
    return result


def _heldout_score(
    model: SeedInvariantTreeCalibrator,
    paths: dict[int, Path],
    hierarchy: Any,
    labels: np.ndarray,
    validation_idx: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    seed_aucst: list[np.ndarray] = []
    seed_wrong: list[np.ndarray] = []
    nlls: list[float] = []
    for seed in HELDOUT_ENVIRONMENTS:
        logits = np.load(paths[seed] / "validation_logits.npy", mmap_mode="r")
        posterior = _calibrate_numpy(model, logits[validation_idx], device)
        independent = hsc_independent_grid(hierarchy, posterior, DENSE_HSC_GRID)
        _, aucst, wrong = _project_and_metrics(
            hierarchy, independent, labels[validation_idx]
        )
        seed_aucst.append(aucst.mean(axis=1))
        seed_wrong.append(wrong.mean(axis=1))
        true_probability = posterior[
            np.arange(len(validation_idx))[:, None],
            np.arange(posterior.shape[1])[None, :],
            labels[validation_idx, None],
        ]
        nlls.append(float(-np.log(np.clip(true_probability, 1e-12, 1.0)).mean()))
    aucst_matrix = np.stack(seed_aucst)
    risk_matrix = np.stack(seed_wrong)
    feasible = np.all(risk_matrix <= 0.08, axis=0)
    if not np.any(feasible):
        selected = None
        min_aucst = -np.inf
        worst_risk = np.inf
    else:
        robust_utility = aucst_matrix.min(axis=0)
        selected = int(np.argmax(np.where(feasible, robust_utility, -np.inf)))
        min_aucst = float(robust_utility[selected])
        worst_risk = float(risk_matrix[:, selected].max())
    return {
        "selected_threshold": (
            None if selected is None else float(DENSE_HSC_GRID[selected])
        ),
        "minimum_heldout_seed_aucst": min_aucst,
        "worst_heldout_seed_risk": worst_risk,
        "worst_heldout_seed_nll": max(nlls),
        "per_seed_aucst": (
            None if selected is None else aucst_matrix[:, selected].tolist()
        ),
        "per_seed_risk": (
            None if selected is None else risk_matrix[:, selected].tolist()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", action="append", required=True, help="SEED=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    paths = _load_environments(args.environment)
    labels, source_indices, metadata = _assert_aligned(paths)
    train_idx, validation_idx = source_partition(len(labels))
    hierarchy = _consensus_tree(paths, labels, train_idx)

    random.seed(MODEL_SEED)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    descendants = torch.as_tensor(
        np.asarray(hierarchy.descendants, dtype=np.float32), device=device
    )
    training_logits = [
        np.load(paths[seed] / "validation_logits.npy", mmap_mode="r")
        for seed in TRAIN_ENVIRONMENTS
    ]
    configurations: list[dict[str, Any]] = []
    best_rank: tuple[float, float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_config: dict[str, Any] | None = None
    for tree_weight in TREE_WEIGHTS:
        for consistency_weight in CONSISTENCY_WEIGHTS:
            torch.manual_seed(MODEL_SEED)
            rng = np.random.default_rng(MODEL_SEED)
            model = SeedInvariantTreeCalibrator(
                len(metadata["classes"]), len(metadata["cutoff_days"])
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-3, weight_decay=1e-4
            )
            history: list[dict[str, float | int]] = []
            for epoch in range(1, args.epochs + 1):
                permutation = rng.permutation(train_idx)
                totals: dict[str, float] = {}
                batches = 0
                model.train()
                for start in range(0, len(permutation), args.batch_size):
                    rows = permutation[start : start + args.batch_size]
                    batch = np.stack(
                        [np.asarray(values[rows], dtype=np.float32) for values in training_logits]
                    )
                    batch_logits = torch.as_tensor(batch, device=device)
                    batch_labels = torch.as_tensor(labels[rows], device=device)
                    calibrated, residual = model(batch_logits)
                    loss, metrics = tree_calibration_objective(
                        calibrated,
                        residual,
                        batch_labels,
                        descendants,
                        tree_weight=tree_weight,
                        consistency_weight=consistency_weight,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    for key, value in metrics.items():
                        totals[key] = totals.get(key, 0.0) + value
                    batches += 1
                history.append(
                    {"epoch": epoch, **{key: value / batches for key, value in totals.items()}}
                )
            model.eval()
            heldout = _heldout_score(
                model, paths, hierarchy, labels, validation_idx, device
            )
            configuration = {
                "tree_weight": tree_weight,
                "consistency_weight": consistency_weight,
                "history": history,
                "heldout": heldout,
            }
            configurations.append(configuration)
            rank = (
                float(heldout["minimum_heldout_seed_aucst"]),
                -float(heldout["worst_heldout_seed_risk"]),
                -float(heldout["worst_heldout_seed_nll"]),
            )
            print(
                f"tree={tree_weight} consistency={consistency_weight} "
                f"min_aucst={rank[0]:.6f} worst_risk={-rank[1]:.6f}",
                flush=True,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                best_config = {
                    "tree_weight": tree_weight,
                    "consistency_weight": consistency_weight,
                    "heldout": heldout,
                }

    if best_state is None or best_config is None:
        raise RuntimeError("no SITCal configuration was trained")
    args.output.mkdir(parents=True, exist_ok=False)
    tree_metadata = {
        "method": "SITCal_consensus_tree",
        "training_environment_seeds": TRAIN_ENVIRONMENTS,
        "source_train_indices_sha256": hashlib.sha256(
            np.asarray(train_idx, dtype=np.int64).tobytes()
        ).hexdigest(),
        "tree_fingerprint": tree_fingerprint(hierarchy),
    }
    save_tree_artifact(args.output / "consensus_tree.npz", hierarchy, tree_metadata)
    temporary = args.output / "best.pt.tmp"
    torch.save(
        {
            "model": best_state,
            "classes": len(metadata["classes"]),
            "cutoffs": len(metadata["cutoff_days"]),
            "hidden": 64,
            "best_config": best_config,
        },
        temporary,
    )
    os.replace(temporary, args.output / "best.pt")
    output_metadata = {
        "status": "COMPLETE",
        "method": "Seed-Invariant Tree Calibration",
        "training_environment_seeds": TRAIN_ENVIRONMENTS,
        "heldout_environment_seeds": HELDOUT_ENVIRONMENTS,
        "source_samples": len(labels),
        "source_train_samples": len(train_idx),
        "source_validation_samples": len(validation_idx),
        "source_indices_sha256": hashlib.sha256(source_indices.tobytes()).hexdigest(),
        "source_train_indices_sha256": tree_metadata["source_train_indices_sha256"],
        "source_validation_indices_sha256": hashlib.sha256(
            np.asarray(validation_idx, dtype=np.int64).tobytes()
        ).hexdigest(),
        "consensus_tree": tree_fingerprint(hierarchy),
        "best_config": best_config,
        "configurations": configurations,
        "environment_checkpoint_hashes": {
            str(seed): json.loads(
                (path / "metadata.json").read_text(encoding="utf-8")
            )["checkpoint_sha256"]
            for seed, path in paths.items()
        },
        "environment_logits_hashes": {
            str(seed): _file_sha256(path / "validation_logits.npy")
            for seed, path in paths.items()
        },
    }
    (args.output / "metadata.json").write_text(
        json.dumps(output_metadata, indent=2), encoding="utf-8"
    )
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps(best_config, indent=2), flush=True)


if __name__ == "__main__":
    main()
