"""Audit whether source-only neighboring crop history improves expert routing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ptcr.confusion_tree import load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.train_catcrops_cumulative_rotation_gate import _load_expert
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


def _features(gate_probability: np.ndarray, spatial: np.ndarray) -> np.ndarray:
    probability = np.asarray(gate_probability, dtype=np.float64).clip(1e-5, 1.0 - 1e-5)
    logit = np.log(probability) - np.log1p(-probability)
    progress = np.linspace(1.0 / probability.shape[1], 1.0, probability.shape[1])
    # Exclude municipality_index (column 2) to prevent a random-parcel spatial
    # split from rewarding location memorization.  Neighbor histograms use only
    # previous-year crops, never contemporaneous labels.
    deployable = np.concatenate([spatial[:, :2], spatial[:, 3:]], axis=1)
    repeated = np.broadcast_to(deployable[:, None], (*probability.shape, len(deployable[0])))
    return np.concatenate(
        [
            logit[..., None],
            np.broadcast_to(progress[None, :, None], (*probability.shape, 1)),
            repeated,
        ],
        axis=-1,
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable-dir", type=Path, required=True)
    parser.add_argument("--dynamic-dir", type=Path, required=True)
    parser.add_argument("--gate-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--spatial-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk-limit", type=float, default=0.08)
    parser.add_argument("--gate-train-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=20260728)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")

    _stable_result, stable, partition = _load_expert(args.stable_dir)
    _dynamic_result, dynamic, dynamic_partition = _load_expert(args.dynamic_dir)
    for key in ("selection_indices", "heldout_source_indices"):
        if not np.array_equal(partition[key], dynamic_partition[key]):
            raise ValueError(f"expert partitions differ: {key}")
    gate = np.load(args.gate_dir / "source_prefix_logits.npz")
    context = np.load(args.context_root / "context.npy", mmap_mode="r")
    spatial = np.load(args.spatial_root / "features.npy", mmap_mode="r")
    hierarchy, _ = load_tree_artifact(args.tree_artifact)
    layout = TreeBranchLayout(hierarchy)

    prepared = {}
    for split, index_key in (
        ("selection", "selection_indices"),
        ("evaluation", "heldout_source_indices"),
    ):
        labels = stable[f"{split}_labels"].astype(np.int64)
        if not np.array_equal(labels, dynamic[f"{split}_labels"]):
            raise ValueError(f"expert labels differ: {split}")
        indices = partition[index_key]
        previous = np.asarray(context[indices, 0], dtype=np.int64)
        target = (previous != labels + 1).astype(np.int64)
        gate_probability = gate[f"{split}_rotation_probability"]
        prepared[split] = {
            "labels": labels,
            "target": target,
            "base_gate": gate_probability,
            "features": _features(gate_probability, np.asarray(spatial[indices])),
            "stable": _softmax(stable[f"{split}_logits"]),
            "dynamic": _softmax(dynamic[f"{split}_logits"]),
        }

    order = np.random.default_rng(args.split_seed).permutation(len(prepared["selection"]["labels"]))
    boundary = int(args.gate_train_fraction * len(order))
    train_index, select_index = order[:boundary], order[boundary:]
    train = prepared["selection"]
    feature_dim = train["features"].shape[-1]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=300, solver="lbfgs"),
    )
    model.fit(
        train["features"][train_index].reshape(-1, feature_dim),
        np.repeat(train["target"][train_index], train["features"].shape[1]),
    )

    def predict(values: dict[str, np.ndarray]) -> np.ndarray:
        shape = values["features"].shape[:2]
        return model.predict_proba(values["features"].reshape(-1, feature_dim))[:, 1].reshape(shape)

    selection_gate = predict(train)[select_index]
    selection_posterior = (
        (1.0 - selection_gate[..., None]) * train["stable"][select_index]
        + selection_gate[..., None] * train["dynamic"][select_index]
    )
    selection_labels = train["labels"][select_index]
    threshold, frontier = _select_hsc_threshold(
        hierarchy, selection_posterior, selection_labels, risk_limit=args.risk_limit
    )
    evaluation = prepared["evaluation"]
    evaluation_gate = predict(evaluation)
    posterior = (
        (1.0 - evaluation_gate[..., None]) * evaluation["stable"]
        + evaluation_gate[..., None] * evaluation["dynamic"]
    )
    labels = evaluation["labels"]
    result = {
        "method": "spatial_previous_crop_augmented_cumulative_gate",
        "claim_status": "source_only_random_parcel_posthoc_mechanism_probe",
        "threshold_selection": {
            "selected_threshold": threshold,
            "selected_metrics": _trajectory_metrics(
                hierarchy, selection_posterior, selection_labels, threshold
            ),
            "frontier": frontier,
        },
        "heldout_source_evaluation": {
            "hsc": _trajectory_metrics(hierarchy, posterior, labels, threshold),
            "leaf": _leaf_metrics(posterior, labels),
            "branch_margin": _margin_metrics(layout, posterior, labels),
        },
        "rotation_gate_heldout_source_diagnostic": {
            "base_per_cutoff_auroc": [
                _binary_auc(evaluation["base_gate"][:, i], evaluation["target"])
                for i in range(evaluation_gate.shape[1])
            ],
            "spatial_per_cutoff_auroc": [
                _binary_auc(evaluation_gate[:, i], evaluation["target"])
                for i in range(evaluation_gate.shape[1])
            ],
        },
        "provenance": {
            "target_data_read": False,
            "municipality_feature_used": False,
            "contemporaneous_neighbor_labels_used": False,
            "spatial_features_sha256": _sha256(args.spatial_root / "features.npy"),
            "stable_logits_sha256": _sha256(args.stable_dir / "source_prefix_logits.npz"),
            "dynamic_logits_sha256": _sha256(args.dynamic_dir / "source_prefix_logits.npz"),
            "gate_logits_sha256": _sha256(args.gate_dir / "source_prefix_logits.npz"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
