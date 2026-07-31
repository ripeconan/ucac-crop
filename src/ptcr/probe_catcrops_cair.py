"""Probe whether causal posterior history predicts unsafe tree refinement."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptcr.eval_occupancy_ltt import three_way_partition
from ptcr.evaluate_catcrops_adapt_select_certify import N_ADAPT, N_CERT, SPLIT_SEED
from ptcr.evaluate_catcrops_sitcal import _load_model
from ptcr.strong_baselines_cache import _class_paths
from ptcr.train_catcrops_sitcal import _softmax

MODEL_SEED = 2026
FEATURE_NAMES = (
    "one_minus_subtree_mass",
    "normalized_leaf_entropy",
    "one_minus_top1_top2_margin",
    "absolute_subtree_mass_change",
    "subtree_mass_drop",
    "leaf_argmax_change",
    "tree_information_coverage",
    "normalized_cutoff_time",
    "mass_deficit_x_specificity",
    "entropy_x_specificity",
    "mass_deficit_x_time_remaining",
    "normalized_leaf_argmax_run_length",
)


class CausalRiskProbe(nn.Module):
    def __init__(self, features: int = len(FEATURE_NAMES)) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(features, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    targets = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    if targets.shape != values.shape or targets.ndim != 1:
        raise ValueError("labels and scores must be aligned vectors")
    positives = int(targets.sum())
    negatives = len(targets) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires both classes")
    ranks = rankdata(values, method="average")
    return float(
        (ranks[targets].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def _leaf_run_length(predictions: np.ndarray) -> np.ndarray:
    result = np.ones_like(predictions, dtype=np.float32)
    for cutoff in range(1, predictions.shape[1]):
        same = predictions[:, cutoff] == predictions[:, cutoff - 1]
        result[:, cutoff] = np.where(same, result[:, cutoff - 1] + 1.0, 1.0)
    return result / np.arange(1, predictions.shape[1] + 1, dtype=np.float32)[None, :]


def ancestor_examples(
    hierarchy: Any,
    posterior: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return causal features, wrong labels, and raw mass-risk scores."""

    post = np.asarray(posterior, dtype=np.float32)
    targets = np.asarray(labels, dtype=np.int64)
    n, cutoffs, classes = post.shape
    if targets.shape != (n,):
        raise ValueError("labels must align with posterior parcels")
    paths = _class_paths(hierarchy)
    predictions = post.argmax(axis=2)
    selected_paths = paths[predictions]
    descendants = np.asarray(hierarchy.descendants, dtype=np.float32)
    node_mass = post @ descendants.T
    selected_mass = np.take_along_axis(node_mass, selected_paths, axis=2)
    candidate_mask = selected_paths != 0

    sorted_probability = np.sort(post, axis=2)
    margin = sorted_probability[:, :, -1] - sorted_probability[:, :, -2]
    entropy = -(post * np.log(np.clip(post, 1e-12, 1.0))).sum(axis=2) / np.log(classes)
    mass_change = np.zeros_like(selected_mass)
    mass_change[:, 1:] = selected_mass[:, 1:] - selected_mass[:, :-1]
    leaf_change = np.zeros((n, cutoffs), dtype=np.float32)
    leaf_change[:, 1:] = predictions[:, 1:] != predictions[:, :-1]
    specificity = np.asarray(hierarchy.information_coverage, dtype=np.float32)[
        selected_paths
    ]
    time = np.broadcast_to(
        np.linspace(0.0, 1.0, cutoffs, dtype=np.float32)[None, :, None],
        selected_mass.shape,
    )
    deficit = 1.0 - selected_mass
    entropy_expanded = np.broadcast_to(entropy[:, :, None], selected_mass.shape)
    margin_deficit = np.broadcast_to((1.0 - margin)[:, :, None], selected_mass.shape)
    leaf_change_expanded = np.broadcast_to(leaf_change[:, :, None], selected_mass.shape)
    run_length = np.broadcast_to(
        _leaf_run_length(predictions)[:, :, None], selected_mass.shape
    )
    features = np.stack(
        (
            deficit,
            entropy_expanded,
            margin_deficit,
            np.abs(mass_change),
            np.maximum(-mass_change, 0.0),
            leaf_change_expanded,
            specificity,
            time,
            deficit * specificity,
            entropy_expanded * specificity,
            deficit * (1.0 - time),
            run_length,
        ),
        axis=-1,
    )
    correctness = np.asarray(hierarchy.descendants, dtype=bool)[
        selected_paths, targets[:, None, None]
    ]
    return (
        features[candidate_mask].astype(np.float32),
        (~correctness[candidate_mask]).astype(np.float32),
        deficit[candidate_mask].astype(np.float32),
    )


def _fit_probe(
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    *,
    epochs: int = 30,
) -> tuple[CausalRiskProbe, np.ndarray, np.ndarray, list[float]]:
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = features.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    standardized = (features - mean) / scale
    dataset = TensorDataset(
        torch.from_numpy(standardized), torch.from_numpy(labels.astype(np.float32))
    )
    generator = torch.Generator().manual_seed(MODEL_SEED)
    loader = DataLoader(
        dataset,
        batch_size=4096,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    torch.manual_seed(MODEL_SEED)
    model = CausalRiskProbe(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history: list[float] = []
    for _ in range(epochs):
        total = 0.0
        count = 0
        model.train()
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            loss = F.binary_cross_entropy_with_logits(
                model(batch_features), batch_labels
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch_features)
            count += len(batch_features)
        history.append(total / count)
    model.eval()
    return model, mean, scale, history


@torch.no_grad()
def _predict(
    model: CausalRiskProbe,
    features: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    result = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), 8192):
        stop = min(start + 8192, len(features))
        batch = torch.from_numpy((features[start:stop] - mean) / scale).to(device)
        result[start:stop] = model(batch).sigmoid().cpu().numpy()
    return result


def _parse_cases(specifications: list[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for specification in specifications:
        seed_text, separator, path_text = specification.partition("=")
        if not separator:
            raise ValueError(f"case must be SEED=PATH: {specification}")
        seed = int(seed_text)
        if seed in result:
            raise ValueError(f"duplicate seed {seed}")
        result[seed] = Path(path_text)
    if not result:
        raise ValueError("at least one case is required")
    return result


def _evaluate_seed(
    seed: int,
    path: Path,
    hierarchy: Any,
    device: torch.device,
) -> dict[str, Any]:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if int(metadata["seed"]) != seed:
        raise ValueError(f"seed/logit-cache mismatch: {path}")
    full_logits = np.load(path / "target_test_logits.npy", mmap_mode="r")
    mask = np.load(path / "target_exclude_same_id_mask.npy").astype(bool)
    labels = np.load(path / "target_test_labels.npy").astype(np.int64)[mask]
    adapt_idx, cert_idx, _ = three_way_partition(
        len(labels), N_ADAPT, N_CERT, SPLIT_SEED
    )
    adapt_posterior = _softmax(np.asarray(full_logits[mask][adapt_idx], dtype=np.float32))
    cert_posterior = _softmax(np.asarray(full_logits[mask][cert_idx], dtype=np.float32))
    train_x, train_y, _ = ancestor_examples(
        hierarchy, adapt_posterior, labels[adapt_idx]
    )
    cert_x, cert_y, baseline_score = ancestor_examples(
        hierarchy, cert_posterior, labels[cert_idx]
    )
    model, mean, scale, history = _fit_probe(train_x, train_y, device)
    probe_score = _predict(model, cert_x, mean, scale, device)
    baseline_auc = binary_auc(cert_y, baseline_score)
    probe_auc = binary_auc(cert_y, probe_score)
    baseline_brier = float(np.square(baseline_score - cert_y).mean())
    probe_brier = float(np.square(probe_score - cert_y).mean())
    return {
        "backbone_seed": seed,
        "n_adaptation_candidates": len(train_y),
        "n_certification_candidates": len(cert_y),
        "certification_wrong_prevalence": float(cert_y.mean()),
        "baseline_auc": baseline_auc,
        "probe_auc": probe_auc,
        "delta_auc": probe_auc - baseline_auc,
        "baseline_brier": baseline_brier,
        "probe_brier": probe_brier,
        "delta_brier": probe_brier - baseline_brier,
        "training_loss_first": history[0],
        "training_loss_last": history[-1],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    auc_deltas = np.asarray([row["delta_auc"] for row in rows])
    brier_deltas = np.asarray([row["delta_brier"] for row in rows])
    summary = {
        "seeds_with_auc_improvement_0_02": int((auc_deltas >= 0.02).sum()),
        "mean_delta_auc": float(auc_deltas.mean()),
        "worst_delta_auc": float(auc_deltas.min()),
        "seeds_with_brier_noninferiority": int((brier_deltas <= 0.0).sum()),
        "mean_delta_brier": float(brier_deltas.mean()),
    }
    summary["gate_passed"] = bool(
        summary["seeds_with_auc_improvement_0_02"] >= 6
        and summary["mean_delta_auc"] >= 0.02
        and summary["worst_delta_auc"] >= -0.01
        and summary["seeds_with_brier_noninferiority"] >= 6
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True, help="SEED=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    random.seed(MODEL_SEED)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _, hierarchy, _, _ = _load_model(args.artifact, device)
    cases = _parse_cases(args.case)
    rows = []
    for position, (seed, path) in enumerate(sorted(cases.items()), start=1):
        row = _evaluate_seed(seed, path, hierarchy, device)
        rows.append(row)
        print(
            f"[{position}/{len(cases)}] seed={seed} "
            f"delta_auc={row['delta_auc']:.6f} "
            f"delta_brier={row['delta_brier']:.6f}",
            flush=True,
        )
    payload = {
        "status": "COMPLETE",
        "experiment": "CAIR causal-risk predictability probe",
        "feature_names": FEATURE_NAMES,
        "summary": summarize(rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
