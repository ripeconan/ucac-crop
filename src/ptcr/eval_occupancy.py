"""Evaluate a trained occupancy policy on validation + target_test.

Loads the occ run's best.pt (policy + leaf_model state) and the same baseline
encoder used to build the confusion tree, then runs hard argmax trajectories
over a descend-bias sweep. Reports AUCST / wrong-branch / final-info per bias,
so the source-risk-calibrated operating point (wrong<=0.10, max AUCST) can be
compared against the same-tree HSC baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ptcr.catcrops_data import (
    PackedCatCropsDataset,
    build_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.confusion_tree import build_confusion_tree
from ptcr.models import build_leaf_model
from ptcr.train_occupancy_policy import (
    OccupancyPolicy,
    TransformerFeatureExtractor,
    _encoder_posterior,
    _trajectory_aucst,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--occ-run", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--biases", type=float, nargs="+",
        default=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    )
    args = parser.parse_args()

    cfg = json.loads((args.occ_run / "config.json").read_text(encoding="utf-8"))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    protocol = build_catcrops_protocol(
        args.packed_root, validation_fraction=0.2, seed=42, target_mode=cfg["target_mode"]
    )
    datasets = {
        "validation": PackedCatCropsDataset(
            args.packed_root, protocol.validation_indices, protocol.classes,
            history=cfg["history"], features=cfg["features"],
        ),
        "target_test": PackedCatCropsDataset(
            args.packed_root, protocol.test_indices, protocol.classes,
            history=cfg["history"], features=cfg["features"],
        ),
    }
    common = {
        "batch_size": 128, "num_workers": 0, "pin_memory": True,
        "collate_fn": collate_catcrops_sequences,
    }
    loaders = {k: DataLoader(v, shuffle=False, **common) for k, v in datasets.items()}

    input_channels = 10 if cfg["features"] == "s2" else 11
    leaf_model = build_leaf_model(
        cfg["model"], input_channels, len(protocol.classes), cfg["d_model"], cfg["layers"],
        cfg["heads"], cfg["feedforward"], cfg.get("dropout", 0.1), 5, "fourier",
    ).to(device)
    base_ckpt = torch.load(args.baseline_checkpoint, map_location=device, weights_only=True)
    leaf_model.load_state_dict(base_ckpt["model"])

    # rebuild the exact confusion tree used during training (baseline posterior)
    val_post, val_labels = _encoder_posterior(
        leaf_model, loaders["validation"], len(protocol.classes), device
    )
    hierarchy = build_confusion_tree(val_post, val_labels, early_fraction=0.5)

    policy = OccupancyPolicy(hierarchy, cfg["d_model"]).to(device)
    occ_ckpt = torch.load(args.occ_run / "best.pt", map_location=device, weights_only=True)
    policy.load_state_dict(occ_ckpt["policy"])
    leaf_model.load_state_dict(occ_ckpt["leaf_model"])  # Ejoint: decision-tuned; E0: baseline

    extractor = TransformerFeatureExtractor(leaf_model).to(device)

    def feature_fn(data, dates, valid):
        return extractor(data, dates, valid)

    policy.eval()
    results: dict[str, list] = {}
    for split, loader in loaders.items():
        labels_acc: list[np.ndarray] = []
        trajs: dict[float, list[np.ndarray]] = {b: [] for b in args.biases}
        for data, dates, lbl in loader:
            data = data.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            labels_acc.append(lbl.numpy())
            for b in args.biases:
                trajs[b].append(policy.hard_trajectory(feature_fn, data, dates, float(b)))
        labels = np.concatenate(labels_acc, axis=0)
        split_res = []
        for b in args.biases:
            traj = np.concatenate(trajs[b], axis=0)
            aucst, wrong, mfi = _trajectory_aucst(hierarchy, traj, labels)
            split_res.append({"bias": b, "aucst": aucst, "mean_wrong": wrong, "mean_final_info": mfi})
        results[split] = split_res

    payload = {
        "occ_run": str(args.occ_run), "baseline_checkpoint": str(args.baseline_checkpoint),
        "n_nodes": hierarchy.n_nodes, "results": results,
    }
    (args.occ_run / "target_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
