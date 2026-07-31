"""Evaluate tree--time v3 calibrated policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_flat_hsc import _trajectory_metrics
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors
from ptcr.tree_time_v1 import _aucst_calendar
from ptcr.tree_time_v3 import rollout_calibrated, select_calibrated


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.artifacts_dir}")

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
    fit = select_calibrated(validation, validation_labels, budgets=tuple(args.budgets))
    val_traj = rollout_calibrated(validation, fit)
    tgt_traj = rollout_calibrated(target, fit)

    result: dict[str, Any] = {
        "method": "tree-time v3 per-(time,class) isotonic P(correct) + risk-matched threshold",
        "version": "v3",
        "not_a_baseline": True,
        "source_logits": str(args.logits_dir.resolve()),
        "source_run": metadata.get("source_run"),
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "seed": args.seed,
        "target_view": target_view,
        "threshold": fit.threshold,
        "risk_budget": fit.risk_target,
        "validation_aucst_fit": fit.val_aucst,
        "validation_wrong_fit": fit.val_wrong,
        "validation_aucst": _aucst_calendar(val_traj, validation_labels, cutoffs),
        "target_aucst": _aucst_calendar(tgt_traj, target_labels, cutoffs),
        "validation": _trajectory_metrics(val_traj, validation_labels, cutoffs),
        "target_test": _trajectory_metrics(tgt_traj, target_labels, cutoffs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, arr in (
        ("validation_trajectory.npy", val_traj),
        ("target_test_trajectory.npy", tgt_traj),
    ):
        np.save(args.artifacts_dir / name, arr.astype(np.int16))
    (args.artifacts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "metrics_sha256": _sha256(args.output),
                "threshold": fit.threshold,
                "risk_budget": fit.risk_target,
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
                "target_aucst": result["target_aucst"],
                "threshold": fit.threshold,
                "risk_budget": fit.risk_target,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
