"""Evaluate tree--time v1 (safe-correct / joint-threshold / blend)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_flat_hsc import _trajectory_metrics as _flat_trajectory_metrics
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors
from ptcr.evaluate_hsc import _trajectory_metrics as _hcat_trajectory_metrics
from ptcr.hsc import HcatHierarchy
from ptcr.tree_time_v1 import (
    _aucst_calendar,
    fit_blend,
    fit_joint_threshold,
    fit_safe_correct,
    rollout_blend,
    rollout_joint_threshold,
    rollout_safe_correct,
    select_risk_and_fit,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(path: Path, values: np.ndarray) -> dict[str, int | str]:
    np.save(path, values.astype(np.int16, copy=False))
    return {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--hierarchy", choices=["cat_root_leaf", "hcat"], default="cat_root_leaf")
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--risk-targets", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--policy",
        choices=["blend", "safe_correct", "joint_threshold"],
        default="blend",
    )
    args = parser.parse_args()

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    # HCAT multi-level: for v1 we still publish leaf-or-root style via class indices
    # mapped through climbing after leaf lock for metrics compatibility.
    # Primary go gate is CatCrops flat hierarchy; HCAT uses same leaf policy then
    # climbs to deepest safe ancestor at each time under held leaf branch.
    if args.policy == "blend":
        fit, chosen_risk, audit = select_risk_and_fit(
            validation,
            validation_labels,
            risk_targets=tuple(args.risk_targets),
            seed=args.seed,
        )
        val_traj = rollout_blend(validation, fit)
        tgt_traj = rollout_blend(target, fit)
        policy_meta: dict[str, Any] = {
            "winner": fit.winner,
            "safe_threshold": fit.safe.probability_threshold,
            "joint_thresholds": fit.joint.thresholds.tolist(),
            "risk_audit_aucst": audit,
            "selected_risk": chosen_risk,
        }
    elif args.policy == "safe_correct":
        chosen_risk = float(args.risk_targets[1] if len(args.risk_targets) > 1 else args.risk_targets[0])
        fit_s = fit_safe_correct(
            validation, validation_labels, risk_target=chosen_risk, seed=args.seed
        )
        val_traj = rollout_safe_correct(validation, fit_s)
        tgt_traj = rollout_safe_correct(target, fit_s)
        policy_meta = {
            "probability_threshold": fit_s.probability_threshold,
            "selected_risk": chosen_risk,
        }
        fit = fit_s
    else:
        chosen_risk = float(args.risk_targets[1] if len(args.risk_targets) > 1 else args.risk_targets[0])
        fit_j = fit_joint_threshold(
            validation, validation_labels, risk_target=chosen_risk
        )
        val_traj = rollout_joint_threshold(validation, fit_j)
        tgt_traj = rollout_joint_threshold(target, fit_j)
        policy_meta = {
            "thresholds": fit_j.thresholds.tolist(),
            "selected_risk": chosen_risk,
        }
        fit = fit_j

    result: dict[str, Any] = {
        "method": "tree-time v1 safe-correct / joint-threshold / blend",
        "version": "v1",
        "not_a_baseline": True,
        "source_logits": str(args.logits_dir.resolve()),
        "source_run": metadata.get("source_run"),
        "hierarchy": args.hierarchy,
        "policy": args.policy,
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "seed": args.seed,
        "target_view": target_view,
        "policy_meta": policy_meta,
        "validation_aucst_unit": _aucst_calendar(val_traj, validation_labels, cutoffs),
        "target_aucst": _aucst_calendar(tgt_traj, target_labels, cutoffs),
        "validation": _flat_trajectory_metrics(val_traj, validation_labels, cutoffs),
        "target_test": _flat_trajectory_metrics(tgt_traj, target_labels, cutoffs),
    }

    # Optional HCAT reporting: map locked leaves to climbing nodes for open metrics.
    if args.hierarchy == "hcat":
        classes = tuple(str(c) for c in metadata["classes"])
        hierarchy = HcatHierarchy.from_classes(classes)
        # Convert 1-based leaf trajectory to hierarchy leaf indices.
        def to_hcat(traj: np.ndarray) -> np.ndarray:
            out = np.zeros_like(traj)
            leaf_idx = hierarchy.leaf_indices
            for t in range(traj.shape[1]):
                pub = traj[:, t] > 0
                out[pub, t] = leaf_idx[traj[pub, t] - 1]
            return out

        val_h = to_hcat(val_traj)
        tgt_h = to_hcat(tgt_traj)
        val_targets = hierarchy.encode_targets(
            [classes[int(i)] for i in validation_labels]
        )
        tgt_targets = hierarchy.encode_targets([classes[int(i)] for i in target_labels])
        result["validation_hcat"] = _hcat_trajectory_metrics(
            hierarchy, val_h, validation_labels, cutoffs, val_targets
        )
        result["target_test_hcat"] = _hcat_trajectory_metrics(
            hierarchy, tgt_h, target_labels, cutoffs, tgt_targets
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    records = {
        "validation_trajectory.npy": _save(
            args.artifacts_dir / "validation_trajectory.npy", val_traj
        ),
        "target_test_trajectory.npy": _save(
            args.artifacts_dir / "target_test_trajectory.npy", tgt_traj
        ),
    }
    manifest = {
        "status": "PASS",
        "metrics_sha256": _sha256(args.output),
        "artifacts": records,
        "policy": args.policy,
        "selected_risk": chosen_risk,
    }
    (args.artifacts_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "target_aucst": result["target_aucst"],
                "policy": args.policy,
                "selected_risk": chosen_risk,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
