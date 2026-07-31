"""Evaluate TSEG and same-tree HSC baselines on frozen posteriors.

Writes TSEG and same-tree projected-HSC trajectories so that a downstream
paired cluster bootstrap can compare them sample-for-sample on the *same*
induced/HCAT tree (the fairness constraint of the TSEG design note).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.confusion_tree import build_confusion_tree, tree_fingerprint
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors
from ptcr.hsc import HcatHierarchy
from ptcr.tseg import (
    fit_tseg_with_diagnostics,
    hierarchical_trajectory_metrics,
    monotone_project_tree,
    rollout_tseg,
    same_tree_hsc_climbing,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _climb_batch(
    tree_kind: str,
    tree: Any,
    post_t: np.ndarray,
    thr: float,
) -> np.ndarray:
    if tree_kind == "confusion":
        return same_tree_hsc_climbing(tree, post_t, thr)
    return tree.climbing(post_t, thr)


def _choose_hsc_threshold(
    tree_kind: str,
    tree: Any,
    validation: np.ndarray,
    validation_labels: np.ndarray,
    desc: np.ndarray,
    info: np.ndarray,
    risk: float,
) -> tuple[float, float]:
    """Source-selected climbing threshold maximising information coverage under
    a wrong-branch budget on validation."""

    best_thr, best_cov = 0.5, -1.0
    for thr in np.linspace(0.05, 0.99, 40):
        ind = np.stack(
            [
                _climb_batch(tree_kind, tree, validation[:, t], float(thr))
                for t in range(validation.shape[1])
            ],
            axis=1,
        )
        wrong = float(np.mean([(~desc[ind[:, t], validation_labels]).mean() for t in range(ind.shape[1])]))
        cov = float(info[ind].mean())
        if wrong <= risk + 1e-6 and cov > best_cov:
            best_cov = cov
            best_thr = float(thr)
    return best_thr, best_cov


def _independent_climbing(
    tree_kind: str,
    tree: Any,
    posterior: np.ndarray,
    thr: float,
) -> np.ndarray:
    return np.stack(
        [
            _climb_batch(tree_kind, tree, posterior[:, t], thr)
            for t in range(posterior.shape[1])
        ],
        axis=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--tree", choices=["confusion", "hcat"], required=True)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--risk-target", type=float, default=0.1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--early-fraction", type=float, default=0.5,
        help="source-val early-season fraction for the induced confusion tree",
    )
    parser.add_argument(
        "--policy", choices=["v0", "v1"], default="v0",
        help="v0 = per-(depth,time) risk gates; v1 = per-depth gates + held-out alpha selection",
    )
    parser.add_argument("--calib-frac", type=float, default=0.7)
    parser.add_argument("--wrong-penalty", type=float, default=1.0)
    parser.add_argument("--wrong-budget", type=float, default=0.10)
    args = parser.parse_args()

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.artifacts_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    metadata = json.loads((args.logits_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(v) for v in metadata["cutoff_days"]]
    validation_logits = np.load(args.logits_dir / "validation_logits.npy", mmap_mode="r")
    target_logits = np.load(args.logits_dir / "target_test_logits.npy", mmap_mode="r")
    validation_labels = np.load(args.logits_dir / "validation_labels.npy")
    target_labels = np.load(args.logits_dir / "target_test_labels.npy")
    target_view = "all"
    if args.target_mask is not None:
        mask = np.load(args.target_mask)
        target_logits = np.asarray(target_logits[mask])
        target_labels = target_labels[mask]
        target_view = args.target_mask.stem

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    validation, target, scales = _calibrated_posteriors(
        validation_logits, target_logits, validation_labels, device
    )

    if args.tree == "confusion":
        tree = build_confusion_tree(
            validation, validation_labels, early_fraction=args.early_fraction
        )
        tree_meta = {"type": "confusion", **tree_fingerprint(tree)}
    else:
        classes = tuple(str(c) for c in metadata["classes"])
        tree = HcatHierarchy.from_classes(classes)
        tree_meta = {"type": "hcat", "n_nodes": len(tree.nodes), "n_classes": len(classes)}

    desc = tree.descendants
    info = tree.information_coverage
    tree_kind = args.tree

    if args.policy == "v1":
        # cluster-safe source-validation split for held-out operating-point
        # selection (region|parcel, matching the bootstrap clustering).
        regions_v = np.load(args.logits_dir / "validation_regions.npy")
        parcels_v = np.load(args.logits_dir / "validation_parcel_ids.npy")
        val_clusters = np.char.add(
            np.char.add(regions_v.astype(str), "|"), parcels_v.astype(str)
        )
        from ptcr.tseg import fit_tseg_v1, rollout_tseg_projected

        # v1 uses the global monotone projection (matching the HSC projected
        # baseline) so the only remaining difference vs HSC is the per-cutoff
        # gate variable (sibling-LR vs mass).
        fit, diag = fit_tseg_v1(
            tree,
            validation,
            validation_labels,
            val_clusters,
            cutoffs,
            select_grid=(0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20),
            wrong_penalty=args.wrong_penalty,
            wrong_budget=args.wrong_budget,
            calib_frac=args.calib_frac,
            seed=args.seed,
            time_varying=False,
            project=True,
        )
        calib_summary = {
            "policy": "v1",
            "selected_alpha": diag["selected_alpha"],
            "heldout_aucst": diag["heldout_aucst"],
            "heldout_wrong": diag["heldout_wrong"],
            "time_varying": diag["time_varying"],
            "project": diag["project"],
        }
    else:
        fit, base_diag = fit_tseg_with_diagnostics(
            tree, validation, validation_labels, risk_target=args.risk_target
        )
        diag = base_diag
        calib_summary = {
            "policy": "v0",
            "n_cells": diag["n_cells"],
            "budget_feasible_cells": diag["budget_feasible_cells"],
            "time_varying": diag["time_varying"],
        }
    if args.policy == "v1":
        val_tseg = rollout_tseg_projected(tree, validation, fit)
        tgt_tseg = rollout_tseg_projected(tree, target, fit)
    else:
        val_tseg = rollout_tseg(tree, validation, fit)
        tgt_tseg = rollout_tseg(tree, target, fit)

    # Same-tree static HSC climbing (independent + monotone projected), at
    # three source-selected risk operating points.
    hsc_metrics: dict[str, Any] = {}
    hsc_trajectories: dict[str, np.ndarray] = {}
    for risk in (0.05, 0.1, 0.2):
        best_thr, _cov = _choose_hsc_threshold(
            tree_kind, tree, validation, validation_labels, desc, info, risk
        )
        val_ind = _independent_climbing(tree_kind, tree, validation, best_thr)
        tgt_ind = _independent_climbing(tree_kind, tree, target, best_thr)
        val_proj = monotone_project_tree(tree, val_ind)
        tgt_proj = monotone_project_tree(tree, tgt_ind)
        tag = str(risk)
        hsc_metrics[tag] = {
            "threshold": best_thr,
            "validation_independent": hierarchical_trajectory_metrics(
                tree, val_ind, validation_labels, cutoffs
            ),
            "validation_projected": hierarchical_trajectory_metrics(
                tree, val_proj, validation_labels, cutoffs
            ),
            "target_independent": hierarchical_trajectory_metrics(
                tree, tgt_ind, target_labels, cutoffs
            ),
            "target_projected": hierarchical_trajectory_metrics(
                tree, tgt_proj, target_labels, cutoffs
            ),
        }
        hsc_trajectories[f"val_proj_{tag}"] = val_proj
        hsc_trajectories[f"tgt_proj_{tag}"] = tgt_proj

    result: dict[str, Any] = {
        "method": (
            f"TSEG {args.policy}: sibling-LR gates"
            + (" + global monotone projection" if args.policy == "v1" else "")
            + ", source-risk calibrated"
        ),
        "paradigm": "sibling-LR hold/descend, source-risk calibrated gates",
        "not_a_baseline": True,
        "source_logits": str(args.logits_dir.resolve()),
        "source_run": metadata.get("source_run"),
        "tree": tree_meta,
        "risk_target": args.risk_target,
        "policy": args.policy,
        "early_fraction": args.early_fraction,
        "seed": args.seed,
        "target_view": target_view,
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "calibration": {
            **calib_summary,
            "n_internal_nodes": fit.n_nodes,
            "max_depth": fit.max_depth,
            "mode": fit.mode,
        },
        "tseg": {
            "validation": hierarchical_trajectory_metrics(
                tree, val_tseg, validation_labels, cutoffs
            ),
            "target_test": hierarchical_trajectory_metrics(
                tree, tgt_tseg, target_labels, cutoffs
            ),
        },
        "same_tree_hsc": hsc_metrics,
    }

    tseg_auc = float(result["tseg"]["target_test"]["auc_correct_information_time"])
    hsc_auc = float(hsc_metrics["0.1"]["target_projected"]["auc_correct_information_time"])
    result["delta_aucst_vs_same_tree_hsc_proj_0.1"] = tseg_auc - hsc_auc
    result["rel_aucst_vs_same_tree_hsc_proj_0.1"] = (tseg_auc - hsc_auc) / max(
        abs(hsc_auc), 1e-12
    )
    result["elapsed_seconds"] = time.time() - t0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(args.artifacts_dir / "tseg_target_trajectory.npy", tgt_tseg.astype(np.int16))
    np.save(args.artifacts_dir / "tseg_validation_trajectory.npy", val_tseg.astype(np.int16))
    # Save risk-0.1 projected HSC trajectories for the paired bootstrap.
    np.save(
        args.artifacts_dir / "hsc_proj_0p1_target_trajectory.npy",
        hsc_trajectories["tgt_proj_0.1"].astype(np.int16),
    )
    np.save(
        args.artifacts_dir / "hsc_proj_0p1_validation_trajectory.npy",
        hsc_trajectories["val_proj_0.1"].astype(np.int16),
    )
    if args.tree == "confusion":
        np.save(args.artifacts_dir / "tree_parent.npy", tree.parent)
        np.save(args.artifacts_dir / "tree_descendants.npy", tree.descendants)
    (args.artifacts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "metrics_sha256": _sha256(args.output),
                "delta_vs_hsc_proj": result["delta_aucst_vs_same_tree_hsc_proj_0.1"],
                "rel_vs_hsc_proj": result["rel_aucst_vs_same_tree_hsc_proj_0.1"],
                "elapsed_seconds": result["elapsed_seconds"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "tseg_aucst": tseg_auc,
                "hsc_proj_aucst": hsc_auc,
                "delta": result["delta_aucst_vs_same_tree_hsc_proj_0.1"],
                "rel": result["rel_aucst_vs_same_tree_hsc_proj_0.1"],
                "tseg_wrong": result["tseg"]["target_test"]["mean_wrong_branch_rate"],
                "hsc_wrong": hsc_metrics["0.1"]["target_projected"]["mean_wrong_branch_rate"],
                "illegal_jump": result["tseg"]["target_test"]["illegal_jump_rate"],
                "elapsed": round(result["elapsed_seconds"], 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
