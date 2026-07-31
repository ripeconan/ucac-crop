"""Evaluator contract: does _trajectory_aucst reproduce the HSC
baseline on the SAME confusion tree + SAME baseline encoder?

If HSC's projected trajectory scores ~0.61 under BOTH our evaluator and the
official hierarchical_trajectory_metrics, the evaluator is fine and D's 0.279
must be an action-space / policy problem (one edge per cutoff vs HSC's
multi-level jump). If the two evaluators disagree, the evaluator is the bug.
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
from ptcr.tseg import (
    hierarchical_trajectory_metrics,
    monotone_project_tree,
    same_tree_hsc_climbing,
)
from ptcr.train_occupancy_policy import MONTH_ENDS, _encoder_posterior, _trajectory_aucst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--history", default="current_year")
    parser.add_argument("--target-mode", default="all")
    parser.add_argument("--features", default="s2")
    parser.add_argument("--model", default="transformer")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    protocol = build_catcrops_protocol(
        args.packed_root, validation_fraction=0.2, seed=42, target_mode=args.target_mode
    )
    datasets = {
        split: PackedCatCropsDataset(
            args.packed_root,
            getattr(protocol, f"{split.replace('target_test', 'test')}_indices"),
            protocol.classes, history=args.history, features=args.features,
        )
        for split in ("validation", "target_test")
    }
    common = {"batch_size": 128, "num_workers": 0, "pin_memory": True,
              "collate_fn": collate_catcrops_sequences}
    loaders = {k: DataLoader(v, shuffle=False, **common) for k, v in datasets.items()}

    input_channels = 10 if args.features == "s2" else 11
    leaf_model = build_leaf_model(
        args.model, input_channels, len(protocol.classes), args.d_model, args.layers,
        args.heads, args.feedforward, 0.1, 5, "fourier",
    ).to(device)
    ckpt = torch.load(args.baseline_checkpoint, map_location=device, weights_only=True)
    leaf_model.load_state_dict(ckpt["model"])

    val_post, val_labels = _encoder_posterior(
        leaf_model, loaders["validation"], len(protocol.classes), device
    )
    tree = build_confusion_tree(val_post, val_labels, early_fraction=0.5)
    print(json.dumps({"step": "confusion_tree", "n_nodes": tree.n_nodes,
                      "n_classes": tree.n_classes}), flush=True)

    cutoffs = list(MONTH_ENDS)
    # calibrate HSC theta on validation (max AUCST s.t. wrong<=0.10)
    best = None
    for thr in np.linspace(0.01, 0.99, 99):
        val_nodes = np.stack(
            [same_tree_hsc_climbing(tree, val_post[:, t, :], float(thr)) for t in range(len(cutoffs))],
            axis=1,
        )
        val_proj = monotone_project_tree(tree, val_nodes)
        m = hierarchical_trajectory_metrics(tree, val_proj, val_labels, cutoffs)
        if m["mean_wrong_branch_rate"] <= 0.10 + 1e-9 and (
            best is None or m["auc_correct_information_time"] > best[1]["auc_correct_information_time"]
        ):
            best = (float(thr), m, val_proj)
    off_aucst = best[1]["auc_correct_information_time"]
    off_wrong = best[1]["mean_wrong_branch_rate"]
    our_aucst, our_wrong, our_mfi = _trajectory_aucst(tree, best[2], val_labels)
    # target HSC with SOURCE-calibrated theta: key attribution — is the target
    # failure calibration-transport (HSC also fails on target) or policy-specific?
    tgt_post, tgt_labels = _encoder_posterior(leaf_model, loaders["target_test"], len(protocol.classes), device)
    tgt_nodes = np.stack([same_tree_hsc_climbing(tree, tgt_post[:, t, :], best[0]) for t in range(len(cutoffs))], axis=1)
    tgt_proj = monotone_project_tree(tree, tgt_nodes)
    tgt_m = hierarchical_trajectory_metrics(tree, tgt_proj, tgt_labels, cutoffs)
    print(json.dumps({
        "step": "hsc_evaluator_check",
        "theta_calibrated": round(best[0], 4),
        "val_hsc_aucst": round(off_aucst, 4),
        "val_hsc_wrong": round(off_wrong, 4),
        "val_our_aucst": round(our_aucst, 4),
        "evaluators_match": bool(abs(our_aucst - off_aucst) < 1e-3),
        "target_hsc_aucst": round(tgt_m["auc_correct_information_time"], 4),
        "target_hsc_wrong": round(tgt_m["mean_wrong_branch_rate"], 4),
        "target_hsc_final_info": round(tgt_m["mean_final_info"], 4),
    }), flush=True)


if __name__ == "__main__":
    main()
