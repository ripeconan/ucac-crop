"""Adapt the official FIRMBOUND-CFL recursion to cached crop posteriors.

The convex regression implementation is imported at runtime from the pinned
official FIRMBOUND checkout.  Fixed-lambda fitting avoids mixing Optuna study
state with the crop benchmark and makes every run fully specified by JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_firmbound_gp import (
    _calibrated_posteriors,
    _policy_metrics,
    _save_policy_artifacts,
    _sha256,
)


def _cfl_config() -> dict[str, Any]:
    """Configuration fields required by the upstream model constructor."""

    return {
        "MAX_HYPER_ITER": 10,
        "NUM_FOLDS": 5,
        "LS_LAMBDAS": [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3],
        "LS_LAMBDAS_MULT_LOW": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1],
        "LS_LAMBDAS_MULT_HIGH": [1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5],
        "LS_LAMBDAS_MULT_FINE": [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    }


def _validate_cfl_sign_contract(
    conditional_mean: Callable[[Any, torch.Tensor], torch.Tensor],
    predict: Callable[[torch.Tensor, Any, float], np.ndarray],
    device: torch.device,
) -> None:
    """Pin the upstream convention: fit negative risk, negate predictions."""

    class SignProbe:
        def predict(self, values: torch.Tensor) -> torch.Tensor:
            return torch.full((len(values),), -0.25, device=values.device)

    values = torch.zeros((2, 2), dtype=torch.float32, device=device)
    model = SignProbe()
    mean = conditional_mean(model, values).detach().cpu().numpy()
    continuation = np.asarray(predict(values, model, 0.1))
    if not np.allclose(mean, 0.25) or not np.allclose(continuation, 0.35):
        raise RuntimeError(
            "the loaded FIRMBOUND-CFL sign convention differs from the frozen adapter contract"
        )


def _fit_recursion(
    posterior: np.ndarray,
    cost: float,
    device: torch.device,
    initialize_model: Callable[[dict[str, Any]], Any],
    conditional_mean: Callable[[Any, torch.Tensor], torch.Tensor],
    *,
    fit_samples: int,
    lambda_value: float,
    t_mult: int,
    seed: int,
) -> list[Any]:
    """Fit the official convex continuation-risk recursion backward in time."""

    if posterior.ndim != 3 or posterior.shape[1] < 2:
        raise ValueError("posterior must have shape [samples, at-least-two-times, classes]")
    if fit_samples < 2 or lambda_value <= 0 or t_mult < 1 or cost < 0:
        raise ValueError("invalid CFL fit_samples, lambda, t_mult, or waiting cost")
    values = torch.as_tensor(np.asarray(posterior, dtype=np.float32), device=device)
    stopping = 1.0 - values.max(dim=2).values
    minimal = stopping[:, -1].clone()
    generator = np.random.default_rng(seed)
    models: list[Any] = []
    config = _cfl_config()
    for time_index in reversed(range(posterior.shape[1] - 1)):
        statistic = values[:, time_index]
        count = min(fit_samples, len(statistic))
        indices = torch.as_tensor(
            generator.choice(len(statistic), size=count, replace=False),
            device=device,
        )
        model = initialize_model(config)
        # Upstream currently leaves T_mult at its constructor default; setting
        # the public attribute makes compute budget an explicit run parameter.
        model.T_mult = t_mult
        model.fit(statistic[indices], -minimal[indices], lambda_=lambda_value)
        mean = conditional_mean(model, statistic)
        minimal = torch.minimum(stopping[:, time_index], mean + cost)
        models.append(model)
    models.reverse()
    return models


def _predict_continuation(
    posterior: np.ndarray,
    models: list[Any],
    cost: float,
    device: torch.device,
    predict: Callable[[torch.Tensor, Any, float], np.ndarray],
    batch_size: int,
) -> np.ndarray:
    if len(models) != posterior.shape[1] - 1 or batch_size < 1:
        raise ValueError("CFL model count or prediction batch size is invalid")
    result = np.empty((len(posterior), len(models)), dtype=np.float32)
    for time_index, model in enumerate(models):
        for start in range(0, len(posterior), batch_size):
            stop = min(start + batch_size, len(posterior))
            statistic = torch.as_tensor(
                posterior[start:stop, time_index], dtype=torch.float32, device=device
            )
            result[start:stop, time_index] = predict(statistic, model, cost)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--firmbound-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fit-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lambda-value", type=float, default=0.1)
    parser.add_argument("--t-mult", type=int, default=3)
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
    if torch.cuda.is_available() and device.type != "cuda":
        raise ValueError("upstream CFL selects CUDA when available; choose a CUDA device")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    added_string_alias = not hasattr(np, "string_")
    if added_string_alias:
        np.string_ = np.bytes_  # type: ignore[attr-defined]
    sys.path.insert(0, str(args.firmbound_source))
    try:
        from models.backward_induction_utils import (  # type: ignore[import-not-found]
            conditional_expectation_G_given_lmbda_cfl,
            initialize_cfl_model,
            predictive_continuation_risk_cfl,
            save_cfl_models,
        )
    finally:
        sys.path.pop(0)
        if added_string_alias:
            delattr(np, "string_")
    _validate_cfl_sign_contract(
        conditional_expectation_G_given_lmbda_cfl,
        predictive_continuation_risk_cfl,
        device,
    )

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
    result: dict[str, Any] = {
        "baseline": "FIRMBOUND-CFL adaptation on calibrated leaf posteriors",
        "official_source": str(args.firmbound_source.resolve()),
        "official_commit": "58e87f9138674155c1ff34ba961c910d64a8977c",
        "source_run": metadata["source_run"],
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "fit_samples": min(args.fit_samples, len(validation)),
        "lambda_value": args.lambda_value,
        "t_mult": args.t_mult,
        "seed": args.seed,
        "target_view": target_view,
        "costs": {},
    }
    if args.model_dir is not None:
        args.model_dir.mkdir(parents=True, exist_ok=True)
    artifact_records: dict[str, dict[str, int | str]] = {}
    if args.artifacts_dir is not None:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for cost in args.costs:
        models = _fit_recursion(
            validation,
            cost,
            device,
            initialize_cfl_model,
            conditional_expectation_G_given_lmbda_cfl,
            fit_samples=args.fit_samples,
            lambda_value=args.lambda_value,
            t_mult=args.t_mult,
            seed=args.seed,
        )
        if args.model_dir is not None:
            save_cfl_models(models, args.model_dir / f"cost_{cost}.pt")
        validation_continuation = _predict_continuation(
            validation,
            models,
            cost,
            device,
            predictive_continuation_risk_cfl,
            args.batch_size,
        )
        target_continuation = _predict_continuation(
            target,
            models,
            cost,
            device,
            predictive_continuation_risk_cfl,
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
