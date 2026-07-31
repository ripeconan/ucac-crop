"""Evaluate official ml_edm triggers on shared calibrated crop posteriors."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.ects import fit_official_trigger, policy_metrics, rollout_trigger
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors


def _stratified_fit_indices(
    labels: np.ndarray, maximum: int, seed: int
) -> np.ndarray:
    """Select a deterministic source-only subset while retaining every class."""

    targets = np.asarray(labels)
    if targets.ndim != 1 or (targets < 0).any():
        raise ValueError("ECTS fit labels must be one-dimensional and known")
    if maximum <= 0 or maximum >= len(targets):
        return np.arange(len(targets), dtype=np.int64)
    classes = np.unique(targets)
    if maximum < len(classes):
        raise ValueError("ECTS fit cap must retain at least one sample per validation class")
    generator = np.random.default_rng(seed)
    selected: list[int] = []
    remaining: list[np.ndarray] = []
    for value in classes:
        indices = np.flatnonzero(targets == value)
        shuffled = generator.permutation(indices)
        selected.append(int(shuffled[0]))
        remaining.append(shuffled[1:])
    pool = np.concatenate(remaining) if remaining else np.empty(0, dtype=np.int64)
    needed = maximum - len(selected)
    if needed:
        selected.extend(generator.choice(pool, size=needed, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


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
    parser.add_argument("--ml-edm-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--strategies", nargs="+", default=["teaser", "economy", "calimera"])
    parser.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.005, 0.01])
    parser.add_argument("--economy-intervals", type=int, default=5)
    parser.add_argument("--teaser-fit-samples", type=int, default=2_048)
    parser.add_argument("--economy-fit-samples", type=int, default=10_000)
    parser.add_argument("--calimera-fit-samples", type=int, default=1_024)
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
        "baseline": "official ml_edm trigger adapters on calibrated leaf posteriors",
        "official_source": str(args.ml_edm_source.resolve()),
        "official_commit": "93ffd9380dc80b30f258e833ad847aa2bdb0559b",
        "source_run": metadata["source_run"],
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "seed": args.seed,
        "target_view": target_view,
        "validation_classes_present": np.unique(validation_labels).astype(int).tolist(),
        "validation_classes_absent": sorted(
            set(range(validation_logits.shape[2]))
            - set(np.unique(validation_labels).astype(int).tolist())
        ),
        "strategies": {},
        "strategy_fit_caps": {
            "teaser": args.teaser_fit_samples,
            "economy": args.economy_fit_samples,
            "calimera": args.calimera_fit_samples,
        },
        "fit_cap_rationale": (
            "source-validation-only feasibility cap for upstream RBF OneClassSVM "
            "grid search and exact RBF KernelRidge; calibration and evaluation remain full"
        ),
        "fixed_output_class_adapter": (
            "initialize upstream trigger state with every frozen posterior class, "
            "including source-validation-absent classes; Economy's initial-prior "
            "cost line receives an observed-class view and empty confidence groups "
            "follow upstream's intended NaN-to-uniform path; do not drop posterior "
            "columns or synthesize labels"
        ),
        "rollout_adapter": (
            "strict vectorization of pinned TEASER, EconomyGamma, and CALIMERA "
            "predict rules; fitted upstream models and first-stop semantics are unchanged"
        ),
    }
    artifact_records: dict[str, dict[str, int | str]] = {}
    if args.artifacts_dir is not None:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name in args.strategies:
        strategy_result: dict[str, Any] = {}
        cap = {
            "teaser": args.teaser_fit_samples,
            "economy": args.economy_fit_samples,
            "calimera": args.calimera_fit_samples,
        }.get(name)
        if cap is None:
            raise ValueError(f"no frozen fit cap configured for strategy {name!r}")
        fit_indices = _stratified_fit_indices(
            validation_labels, cap, args.seed
        )
        strategy_result["fit_samples"] = int(len(fit_indices))
        strategy_result["fit_classes_present"] = int(
            len(np.unique(validation_labels[fit_indices]))
        )
        if args.artifacts_dir is not None:
            indices_path = args.artifacts_dir / f"{name}_source_fit_indices.npy"
            np.save(indices_path, fit_indices)
            artifact_records[indices_path.name] = {
                "bytes": indices_path.stat().st_size,
                "sha256": _sha256(indices_path),
            }
        for cost in args.costs:
            trigger = fit_official_trigger(
                name,
                args.ml_edm_source,
                validation[fit_indices],
                validation_labels[fit_indices],
                cutoffs,
                cost,
                intervals=args.economy_intervals,
                seed=args.seed,
            )
            validation_decision = rollout_trigger(trigger, validation, cutoffs)
            target_decision = rollout_trigger(trigger, target, cutoffs)
            strategy_result[str(cost)] = {
                "validation": policy_metrics(
                    validation, validation_labels, validation_decision, cutoffs, cost
                ),
                "target_test": policy_metrics(
                    target, target_labels, target_decision, cutoffs, cost
                ),
            }
            if args.artifacts_dir is not None:
                tag = str(cost).replace(".", "p")
                _save_decision(
                    args.artifacts_dir,
                    f"{name}_cost_{tag}_validation",
                    validation_decision,
                    artifact_records,
                )
                _save_decision(
                    args.artifacts_dir,
                    f"{name}_cost_{tag}_target_test",
                    target_decision,
                    artifact_records,
                )
            print(json.dumps({"strategy": name, "cost": cost}), flush=True)
        result["strategies"][name] = strategy_result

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
