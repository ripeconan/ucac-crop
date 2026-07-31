"""Adapt the official FIRMBOUND-GP recursion to cached crop posteriors.

This is a competing flat-label optimal-stopping baseline, not the PTCR method.
The GP model and training helpers are imported at runtime from the pinned MIT-
licensed official FIRMBOUND repository (Akinori F. Ebihara et al., ICLR 2025).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_hsc import _fit_inverse_temperature, _macro_f1, _softmax


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _first_stop(
    stopping_risk: np.ndarray,
    continuation_risk: np.ndarray,
) -> np.ndarray:
    """Return the first stop index, forcing a decision at the horizon."""
    if stopping_risk.ndim != 2:
        raise ValueError("stopping_risk must have shape [samples, time]")
    if continuation_risk.shape != (len(stopping_risk), stopping_risk.shape[1] - 1):
        raise ValueError("continuation_risk must omit the forced final decision")
    should_stop = stopping_risk[:, :-1] <= continuation_risk
    should_stop = np.concatenate(
        [should_stop, np.ones((len(should_stop), 1), dtype=bool)], axis=1
    )
    return should_stop.argmax(axis=1)


def _policy_metrics(
    posterior: np.ndarray,
    labels: np.ndarray,
    continuation_risk: np.ndarray,
    cutoff_days: list[int],
    cost: float,
) -> dict[str, float | int]:
    stop_index, predictions = _policy_arrays(posterior, continuation_risk)
    known = labels >= 0
    accuracy = float((predictions[known] == labels[known]).mean()) if known.any() else 0.0
    macro_f1 = (
        _macro_f1(predictions[known], labels[known], posterior.shape[2])
        if known.any()
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_cutoff_day": float(np.asarray(cutoff_days)[stop_index].mean()),
        "mean_stop_index": float(stop_index.mean()),
        "forced_horizon_fraction": float((stop_index == len(cutoff_days) - 1).mean()),
        "flat_bayes_risk": float((1.0 - accuracy) + cost * stop_index.mean()),
        "samples": int(known.sum()),
        "total_samples": len(labels),
        "unknown_label_samples": int((~known).sum()),
    }


def _policy_arrays(
    posterior: np.ndarray, continuation_risk: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    stopping_risk = 1.0 - posterior.max(axis=2)
    stop_index = _first_stop(stopping_risk, continuation_risk)
    rows = np.arange(len(posterior))
    predictions = posterior[rows, stop_index].argmax(axis=1)
    return stop_index.astype(np.int32), predictions.astype(np.int32)


def _save_policy_artifacts(
    root: Path,
    prefix: str,
    posterior: np.ndarray,
    continuation_risk: np.ndarray,
    records: dict[str, dict[str, int | str]],
) -> None:
    stop_index, predictions = _policy_arrays(posterior, continuation_risk)
    for suffix, values, dtype in (
        ("stop_index", stop_index, np.int8),
        ("predictions", predictions, np.int16),
    ):
        path = root / f"{prefix}_{suffix}.npy"
        np.save(path, np.asarray(values, dtype=dtype))
        records[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def _calibrated_posteriors(
    validation_logits: np.ndarray,
    target_logits: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    validation = np.empty(validation_logits.shape, dtype=np.float32)
    target = np.empty(target_logits.shape, dtype=np.float32)
    scales: list[float] = []
    for time_index in range(validation_logits.shape[1]):
        scale = _fit_inverse_temperature(validation_logits[:, time_index], labels, device)
        scales.append(scale)
        validation[:, time_index] = _softmax(
            np.asarray(validation_logits[:, time_index], dtype=np.float32) * scale
        )
        target[:, time_index] = _softmax(
            np.asarray(target_logits[:, time_index], dtype=np.float32) * scale
        )
    return validation, target, scales


def _fit_recursion(
    posterior: np.ndarray,
    cost: float,
    device: torch.device,
    initialize_gp: Callable[..., Any],
    fit_gp: Callable[..., Any],
    conditional_mean: Callable[..., Any],
    epochs: int,
    batch_size: int,
    inducing_points: int,
) -> tuple[list[Any], list[Any]]:
    values = torch.as_tensor(posterior, device=device)
    stopping = 1.0 - values.max(dim=2).values
    minimal = stopping[:, -1].clone()
    models: list[Any] = []
    likelihoods: list[Any] = []
    for time_index in reversed(range(posterior.shape[1] - 1)):
        statistic = values[:, time_index]
        model, likelihood, _ = initialize_gp(statistic, inducing_points)
        _, model = fit_gp(model, likelihood, statistic, minimal, epochs, batch_size)
        mean, _, _ = conditional_mean(model, likelihood, statistic)
        minimal = torch.minimum(stopping[:, time_index], mean + cost)
        models.append(model.cpu())
        likelihoods.append(likelihood.cpu())
    models.reverse()
    likelihoods.reverse()
    return models, likelihoods


def _predict_continuation(
    posterior: np.ndarray,
    models: list[Any],
    likelihoods: list[Any],
    cost: float,
    device: torch.device,
    predict: Callable[..., np.ndarray],
    batch_size: int,
) -> np.ndarray:
    result = np.empty((len(posterior), posterior.shape[1] - 1), dtype=np.float32)
    for time_index, (model, likelihood) in enumerate(zip(models, likelihoods)):
        model.to(device)
        likelihood.to(device)
        for start in range(0, len(posterior), batch_size):
            stop = min(start + batch_size, len(posterior))
            statistic = torch.as_tensor(
                posterior[start:stop, time_index], device=device
            )
            result[start:stop, time_index] = predict(
                statistic, likelihood, model, cost
            )
        model.cpu()
        likelihood.cpu()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--firmbound-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fit-samples", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--inducing-points", type=int, default=128)
    parser.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.005, 0.01])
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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # The pinned reference implementation annotates one helper with the NumPy 1.x
    # alias np.string_. Keep the upstream checkout immutable and provide the
    # removed alias only for import compatibility under our pinned NumPy 2.1.
    added_string_alias = not hasattr(np, "string_")
    if added_string_alias:
        np.string_ = np.bytes_  # type: ignore[attr-defined]
    sys.path.insert(0, str(args.firmbound_source))
    try:
        from models.backward_induction_utils import (  # type: ignore[import-not-found]
            conditional_expectation_G_given_lmbda,
            initialize_Gaussian_process_model,
            predictive_continuation_risk,
            stochastic_variational_ELBO_maximization,
        )
    finally:
        sys.path.pop(0)
        if added_string_alias:
            delattr(np, "string_")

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
    validation, target, scales = _calibrated_posteriors(
        validation_logits, target_logits, validation_labels, device
    )
    generator = np.random.default_rng(args.seed)
    fit_indices = generator.choice(
        len(validation), size=min(args.fit_samples, len(validation)), replace=False
    )

    result: dict[str, Any] = {
        "baseline": "FIRMBOUND-GP adaptation on calibrated leaf posteriors",
        "source_run": metadata["source_run"],
        "official_source": str(args.firmbound_source),
        "official_commit": "58e87f9138674155c1ff34ba961c910d64a8977c",
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "fit_samples": len(fit_indices),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "inducing_points": args.inducing_points,
        "seed": args.seed,
        "target_view": target_view,
        "costs": {},
    }
    artifact_records: dict[str, dict[str, int | str]] = {}
    if args.artifacts_dir is not None:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for cost in args.costs:
        # Use the same sampled inducing locations and parameter initialization
        # across costs so changes in the stopping curve are attributable to the
        # waiting cost rather than a different GP randomization.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        models, likelihoods = _fit_recursion(
            validation[fit_indices],
            cost,
            device,
            initialize_Gaussian_process_model,
            stochastic_variational_ELBO_maximization,
            conditional_expectation_G_given_lmbda,
            args.epochs,
            args.batch_size,
            args.inducing_points,
        )
        validation_continuation = _predict_continuation(
            validation,
            models,
            likelihoods,
            cost,
            device,
            predictive_continuation_risk,
            args.batch_size,
        )
        target_continuation = _predict_continuation(
            target,
            models,
            likelihoods,
            cost,
            device,
            predictive_continuation_risk,
            args.batch_size,
        )
        result["costs"][str(cost)] = {
            "validation": _policy_metrics(
                validation, validation_labels, validation_continuation, cutoffs, cost
            ),
            "target_test": _policy_metrics(
                target, target_labels, target_continuation, cutoffs, cost
            ),
        }
        if args.artifacts_dir is not None:
            tag = str(cost).replace(".", "p")
            _save_policy_artifacts(
                args.artifacts_dir,
                f"cost_{tag}_validation",
                validation,
                validation_continuation,
                artifact_records,
            )
            _save_policy_artifacts(
                args.artifacts_dir,
                f"cost_{tag}_target_test",
                target,
                target_continuation,
                artifact_records,
            )
        print(json.dumps({"cost": cost, **result["costs"][str(cost)]}), flush=True)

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
