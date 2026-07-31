"""Evaluate ELECTS-style learned halting on shared crop posteriors."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.ects import policy_metrics
from ptcr.elects_policy import (
    load_elects_modules,
    rollout_elects_stopping,
    select_alpha_by_cost,
)
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_decision(
    root: Path,
    prefix: str,
    decision: Any,
    records: dict[str, dict[str, int | str]],
) -> None:
    for suffix, values, dtype in (
        ("stop_index", decision.stop_index, np.int8),
        ("predictions", decision.predictions, np.int16),
    ):
        path = root / f"{prefix}_{suffix}.npy"
        np.save(path, np.asarray(values, dtype=dtype))
        records[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--elects-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.005, 0.01])
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.1, 0.3, 0.5, 0.7, 0.9],
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dims", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.artifacts_dir is not None and args.artifacts_dir.exists() and any(
        args.artifacts_dir.iterdir()
    ):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    _, _, commit = load_elects_modules(args.elects_source)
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
            raise ValueError("target mask must be a boolean vector matching target labels")
        target_logits = np.asarray(target_logits[mask])
        target_labels = target_labels[mask]
        target_view = args.target_mask.stem

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    validation, target, scales = _calibrated_posteriors(
        validation_logits, target_logits, validation_labels, device
    )

    result: dict[str, Any] = {
        "baseline": (
            "ELECTS EarlyRewardLoss + decision head on frozen calibrated leaf "
            "log-posteriors; encoder weights remain fixed"
        ),
        "official_source": str(args.elects_source.resolve()),
        "official_commit": commit,
        "source_run": metadata["source_run"],
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "seed": args.seed,
        "target_view": target_view,
        "alpha_grid": [float(value) for value in args.alphas],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_dims": args.hidden_dims,
        "selection": (
            "for each waiting cost, choose alpha on source validation by "
            "minimum flat Bayes risk; target labels never enter selection"
        ),
        "costs": {},
    }
    artifact_records: dict[str, dict[str, int | str]] = {}
    if args.artifacts_dir is not None:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    for cost in args.costs:
        fit = select_alpha_by_cost(
            validation,
            validation_labels,
            cost,
            alphas=list(args.alphas),
            device=device,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_dims=args.hidden_dims,
        )
        validation_decision = rollout_elects_stopping(validation, fit, device)
        target_decision = rollout_elects_stopping(target, fit, device)
        result["costs"][str(cost)] = {
            "selected_alpha": fit.alpha,
            "epochs_run": fit.epochs_run,
            "best_validation_selection_risk": fit.best_validation_risk,
            "validation": policy_metrics(
                validation, validation_labels, validation_decision, cutoffs, cost
            ),
            "target_test": policy_metrics(
                target, target_labels, target_decision, cutoffs, cost
            ),
        }
        if args.artifacts_dir is not None:
            tag = str(cost).replace(".", "p")
            state_path = args.artifacts_dir / f"elects_cost_{tag}_state.pt"
            torch.save(
                {
                    "state_dict": fit.state_dict,
                    "alpha": fit.alpha,
                    "hidden_dims": fit.hidden_dims,
                },
                state_path,
            )
            artifact_records[state_path.name] = {
                "bytes": state_path.stat().st_size,
                "sha256": _sha256(state_path),
            }
            _save_decision(
                args.artifacts_dir,
                f"elects_cost_{tag}_validation",
                validation_decision,
                artifact_records,
            )
            _save_decision(
                args.artifacts_dir,
                f"elects_cost_{tag}_target_test",
                target_decision,
                artifact_records,
            )
        print(json.dumps({"cost": cost, "alpha": fit.alpha}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.artifacts_dir is not None:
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
