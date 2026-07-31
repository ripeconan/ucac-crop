"""Evaluate the minimal tree--time wait/hold/descend prototype."""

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
from ptcr.evaluate_hsc import _manifest_codes, _trajectory_metrics as _hcat_trajectory_metrics
from ptcr.hsc import HcatHierarchy
from ptcr.tree_time import (
    fit_cat_tree_time,
    fit_hcat_tree_time,
    rollout_cat_tree_time,
    rollout_hcat_tree_time,
    select_risk_target,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_trajectory(
    root: Path, name: str, values: np.ndarray, records: dict[str, dict[str, int | str]]
) -> None:
    path = root / f"{name}.npy"
    np.save(path, values.astype(np.int16, copy=False))
    records[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument(
        "--hierarchy",
        choices=["cat_root_leaf", "hcat"],
        required=True,
    )
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.005, 0.01])
    parser.add_argument(
        "--risk-targets",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2],
    )
    parser.add_argument("--n-bins", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--select-risk",
        action="store_true",
        help="source-only risk-target selection per cost (default: run all risk targets)",
    )
    args = parser.parse_args()

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    metadata = json.loads((args.logits_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(value) for value in metadata["cutoff_days"]]
    validation_logits = np.load(args.logits_dir / "validation_logits.npy", mmap_mode="r")
    target_logits = np.load(args.logits_dir / "target_test_logits.npy", mmap_mode="r")
    validation_labels = np.load(args.logits_dir / "validation_labels.npy")
    target_labels = np.load(args.logits_dir / "target_test_labels.npy")
    target_view = "all"
    if args.target_mask is not None:
        mask = np.load(args.target_mask)
        if mask.shape != target_labels.shape or mask.dtype != np.bool_:
            raise ValueError("target mask must match target labels")
        target_logits = np.asarray(target_logits[mask])
        target_labels = target_labels[mask]
        target_view = args.target_mask.stem

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    validation, target, scales = _calibrated_posteriors(
        validation_logits, target_logits, validation_labels, device
    )

    hierarchy: HcatHierarchy | None = None
    target_codes = None
    if args.hierarchy == "hcat":
        classes = tuple(str(value) for value in metadata["classes"])
        hierarchy = HcatHierarchy.from_classes(classes)
        # Prefer explicit HCAT codes when a manifest is present.
        manifest = args.logits_dir / "target_test_manifest.csv"
        if manifest.is_file():
            target_codes = _manifest_codes(manifest)
            if args.target_mask is not None:
                target_codes = [target_codes[i] for i, keep in enumerate(mask) if keep]

    result: dict[str, Any] = {
        "method": (
            "minimal unified tree-time wait/hold/descend policy on frozen "
            "calibrated leaf posteriors (proposed-method prototype v0)"
        ),
        "not_a_baseline": True,
        "source_logits": str(args.logits_dir.resolve()),
        "source_run": metadata.get("source_run"),
        "hierarchy": args.hierarchy,
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "seed": args.seed,
        "target_view": target_view,
        "n_bins": args.n_bins,
        "select_risk": bool(args.select_risk),
        "costs": {},
    }
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_records: dict[str, dict[str, int | str]] = {}

    for cost in args.costs:
        cost_result: dict[str, Any] = {}
        risk_grid = list(args.risk_targets)
        if args.select_risk:
            fit, chosen = select_risk_target(
                validation,
                validation_labels,
                waiting_cost=cost,
                risk_targets=tuple(risk_grid),
                n_bins=args.n_bins,
                hierarchy=hierarchy,
            )
            risk_grid = [chosen]
            fits = {chosen: fit}
        else:
            fits = {}
            for risk_target in risk_grid:
                if hierarchy is None:
                    fits[risk_target] = fit_cat_tree_time(
                        validation,
                        validation_labels,
                        waiting_cost=cost,
                        risk_target=risk_target,
                        n_bins=args.n_bins,
                    )
                else:
                    fits[risk_target] = fit_hcat_tree_time(
                        hierarchy,
                        validation,
                        validation_labels,
                        waiting_cost=cost,
                        risk_target=risk_target,
                        n_bins=args.n_bins,
                    )

        for risk_target in risk_grid:
            fit = fits[risk_target]
            if hierarchy is None:
                val_traj = rollout_cat_tree_time(validation, fit)
                tgt_traj = rollout_cat_tree_time(target, fit)
                metrics = {
                    "validation": _flat_trajectory_metrics(
                        val_traj, validation_labels, cutoffs
                    ),
                    "target_test": _flat_trajectory_metrics(
                        tgt_traj, target_labels, cutoffs
                    ),
                }
            else:
                val_traj = rollout_hcat_tree_time(hierarchy, validation, fit)
                tgt_traj = rollout_hcat_tree_time(hierarchy, target, fit)
                if target_codes is None:
                    # Closed evaluation against integer class indices encoded as
                    # leaf HCAT codes from metadata order.
                    classes = hierarchy.classes
                    val_targets = hierarchy.encode_targets(
                        [classes[int(i)] for i in validation_labels]
                    )
                    tgt_targets = hierarchy.encode_targets(
                        [classes[int(i)] for i in target_labels]
                    )
                else:
                    val_targets = hierarchy.encode_targets(
                        [hierarchy.classes[int(i)] for i in validation_labels]
                    )
                    tgt_targets = hierarchy.encode_targets(target_codes)
                metrics = {
                    "validation": _hcat_trajectory_metrics(
                        hierarchy, val_traj, validation_labels, cutoffs, val_targets
                    ),
                    "target_test": _hcat_trajectory_metrics(
                        hierarchy, tgt_traj, target_labels, cutoffs, tgt_targets
                    ),
                }
            key = str(risk_target)
            cost_result[key] = {
                "selected_risk_target": risk_target,
                "waiting_cost": cost,
                "mode": fit.mode,
                **metrics,
            }
            tag_c = str(cost).replace(".", "p")
            tag_r = str(risk_target).replace(".", "p")
            cont_path = args.artifacts_dir / f"cost_{tag_c}_risk_{tag_r}_continuation.npy"
            np.save(cont_path, fit.continuation_risk.astype(np.float32))
            artifact_records[cont_path.name] = {
                "bytes": cont_path.stat().st_size,
                "sha256": _sha256(cont_path),
            }
            _save_trajectory(
                args.artifacts_dir,
                f"cost_{tag_c}_risk_{tag_r}_validation",
                val_traj,
                artifact_records,
            )
            _save_trajectory(
                args.artifacts_dir,
                f"cost_{tag_c}_risk_{tag_r}_target_test",
                tgt_traj,
                artifact_records,
            )
            print(
                json.dumps({"cost": cost, "risk_target": risk_target}),
                flush=True,
            )
        result["costs"][str(cost)] = cost_result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest = {
        "status": "PASS",
        "source_logits": str(args.logits_dir),
        "target_view": target_view,
        "metrics_sha256": _sha256(args.output),
        "artifacts": artifact_records,
    }
    (args.artifacts_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
