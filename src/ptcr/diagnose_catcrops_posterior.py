"""Diagnose CatCrops posterior instability across frozen backbone seeds.

The diagnostic consumes existing prefix-logit caches.  It compares raw
backbones, source-validation temperature scaling, and two predeclared
three-seed ensembles.  A target-calibration fitted temperature is also
reported as a diagnostic ceiling, but is explicitly marked ineligible for a
same-sample LTT certificate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from ptcr.eval_occupancy_ltt import _fixed_random_partition

EPS = 1e-12


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    values = np.asarray(scores, dtype=np.float32) / np.float32(temperature)
    shifted = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def _nll_from_scores(scores: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probabilities = _softmax(scores, temperature)
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    repeated = np.repeat(np.asarray(labels, dtype=np.int64), probabilities.shape[1])
    return float(-np.log(np.clip(flat[np.arange(len(flat)), repeated], EPS, 1.0)).mean())


def fit_temperature(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit one shared scalar temperature over every parcel and cutoff."""

    result = minimize_scalar(
        lambda log_temperature: _nll_from_scores(scores, labels, float(np.exp(log_temperature))),
        bounds=(-3.0, 3.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    if not result.success:
        raise RuntimeError(f"temperature fit failed: {result.message}")
    temperature = float(np.exp(result.x))
    return temperature, float(result.fun)


def posterior_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    temperature: float = 1.0,
    bins: int = 15,
) -> dict[str, Any]:
    if bins < 2:
        raise ValueError("bins must be at least two")
    probabilities = _softmax(scores, temperature)
    n, cutoffs, classes = probabilities.shape
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (n,) or np.any((labels < 0) | (labels >= classes)):
        raise ValueError("labels do not match posterior shape")
    flat = probabilities.reshape(-1, classes)
    targets = np.repeat(labels, cutoffs)
    predictions = flat.argmax(axis=1)
    confidence = flat.max(axis=1)
    correct = predictions == targets
    true_probability = flat[np.arange(len(flat)), targets]
    one_hot = np.eye(classes, dtype=np.float32)[targets]
    brier = np.square(flat - one_hot).sum(axis=1)
    entropy = -(flat * np.log(np.clip(flat, EPS, 1.0))).sum(axis=1)

    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_index = np.minimum(np.searchsorted(edges, confidence, side="right") - 1, bins - 1)
    ece = 0.0
    for index in range(bins):
        mask = bin_index == index
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )

    per_cutoff: list[dict[str, float | int]] = []
    for cutoff in range(cutoffs):
        cutoff_prob = probabilities[:, cutoff]
        cutoff_pred = cutoff_prob.argmax(axis=1)
        cutoff_true = cutoff_prob[np.arange(n), labels]
        cutoff_one_hot = np.eye(classes, dtype=np.float32)[labels]
        cutoff_entropy = -(cutoff_prob * np.log(np.clip(cutoff_prob, EPS, 1.0))).sum(axis=1)
        per_cutoff.append(
            {
                "cutoff_index": cutoff,
                "accuracy": float((cutoff_pred == labels).mean()),
                "nll": float(-np.log(np.clip(cutoff_true, EPS, 1.0)).mean()),
                "brier": float(np.square(cutoff_prob - cutoff_one_hot).sum(axis=1).mean()),
                "mean_confidence": float(cutoff_prob.max(axis=1).mean()),
                "mean_entropy": float(cutoff_entropy.mean()),
            }
        )
    return {
        "samples": n,
        "parcel_cutoff_predictions": len(flat),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.clip(true_probability, EPS, 1.0)).mean()),
        "brier": float(brier.mean()),
        "ece_15bin": ece,
        "mean_confidence": float(confidence.mean()),
        "mean_entropy": float(entropy.mean()),
        "per_cutoff": per_cutoff,
    }


@dataclass(frozen=True)
class Cache:
    seed: int
    path: Path
    metadata: dict[str, Any]
    validation_scores: np.ndarray
    target_scores: np.ndarray
    validation_labels: np.ndarray
    target_labels: np.ndarray
    target_mask: np.ndarray


def _load_cache(seed: int, path: Path) -> Cache:
    if not (path / "_SUCCESS").is_file():
        raise ValueError(f"incomplete logit cache: {path}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if int(metadata["seed"]) != seed:
        raise ValueError(f"seed/path mismatch for {path}")
    return Cache(
        seed=seed,
        path=path,
        metadata=metadata,
        validation_scores=np.load(path / "validation_logits.npy", mmap_mode="r"),
        target_scores=np.load(path / "target_test_logits.npy", mmap_mode="r"),
        validation_labels=np.load(path / "validation_labels.npy"),
        target_labels=np.load(path / "target_test_labels.npy"),
        target_mask=np.load(path / "target_exclude_same_id_mask.npy").astype(bool),
    )


def _assert_aligned(caches: list[Cache]) -> None:
    if len(caches) != 3 or len({cache.seed for cache in caches}) != 3:
        raise ValueError("exactly three distinct backbone seeds are required")
    reference = caches[0]
    for cache in caches[1:]:
        for field in (
            "classes",
            "cutoff_days",
            "source_train_validation_sha256",
            "exclude_protocol_split_sha256",
        ):
            if cache.metadata[field] != reference.metadata[field]:
                raise ValueError(f"cache metadata differ in {field}")
        for name in ("validation_labels", "target_labels", "target_mask"):
            if not np.array_equal(getattr(cache, name), getattr(reference, name)):
                raise ValueError(f"cache arrays differ in {name}")
        if cache.validation_scores.shape != reference.validation_scores.shape:
            raise ValueError("validation score shapes differ")
        if cache.target_scores.shape != reference.target_scores.shape:
            raise ValueError("target score shapes differ")


def _mean_logits(caches: list[Cache], split: str) -> np.ndarray:
    values = [np.asarray(getattr(cache, f"{split}_scores"), dtype=np.float32) for cache in caches]
    return np.mean(values, axis=0, dtype=np.float32)


def _mean_probability_scores(caches: list[Cache], split: str) -> np.ndarray:
    mean_probability = np.zeros_like(getattr(caches[0], f"{split}_scores"), dtype=np.float32)
    for cache in caches:
        mean_probability += _softmax(getattr(cache, f"{split}_scores")) / len(caches)
    return np.log(np.clip(mean_probability, EPS, 1.0))


def _pairwise_disagreement(scores: list[np.ndarray]) -> dict[str, float]:
    predictions = [np.asarray(value).argmax(axis=-1) for value in scores]
    result: dict[str, float] = {}
    for left in range(len(predictions)):
        for right in range(left + 1, len(predictions)):
            result[f"{left}_vs_{right}"] = float((predictions[left] != predictions[right]).mean())
    return result


def diagnose(caches: list[Cache], *, n_cal: int, split_seed: int) -> dict[str, Any]:
    _assert_aligned(caches)
    caches = sorted(caches, key=lambda cache: cache.seed)
    seeds = [cache.seed for cache in caches]
    reference = caches[0]
    target_population = np.flatnonzero(reference.target_mask)
    cal_full, test = _fixed_random_partition(target_population, n_cal, split_seed)
    validation_labels = reference.validation_labels
    target_labels = reference.target_labels

    variants: list[dict[str, Any]] = []

    def add_family(
        name: str,
        member_seeds: list[int],
        aggregation: str,
        validation_factory: Callable[[], np.ndarray],
        target_factory: Callable[[], np.ndarray],
    ) -> None:
        validation_scores = validation_factory()
        target_scores = target_factory()
        source_temperature, source_fit_nll = fit_temperature(validation_scores, validation_labels)
        target_temperature, target_fit_nll = fit_temperature(
            target_scores[cal_full], target_labels[cal_full]
        )
        for calibration, temperature, fit_split, fit_nll, eligibility in (
            ("raw", 1.0, "none", None, "eligible_fixed_candidate"),
            (
                "source_temperature",
                source_temperature,
                "source_validation",
                source_fit_nll,
                "eligible_fixed_before_target_calibration",
            ),
            (
                "target_temperature_diagnostic",
                target_temperature,
                "target_calibration",
                target_fit_nll,
                "diagnostic_only_not_same_sample_LTT_eligible",
            ),
        ):
            variants.append(
                {
                    "name": f"{name}__{calibration}",
                    "member_seeds": member_seeds,
                    "aggregation": aggregation,
                    "calibration": calibration,
                    "temperature": temperature,
                    "temperature_fit_split": fit_split,
                    "temperature_fit_nll": fit_nll,
                    "ltt_eligibility": eligibility,
                    "metrics": {
                        "source_validation": posterior_metrics(
                            validation_scores, validation_labels, temperature=temperature
                        ),
                        "target_calibration": posterior_metrics(
                            target_scores[cal_full],
                            target_labels[cal_full],
                            temperature=temperature,
                        ),
                        "target_test": posterior_metrics(
                            target_scores[test], target_labels[test], temperature=temperature
                        ),
                    },
                }
            )

    for cache in caches:
        add_family(
            f"seed{cache.seed}",
            [cache.seed],
            "single_backbone_logits",
            lambda cache=cache: np.asarray(cache.validation_scores),
            lambda cache=cache: np.asarray(cache.target_scores),
        )

    add_family(
        "ensemble_logit_mean",
        seeds,
        "arithmetic_mean_logits",
        lambda: _mean_logits(caches, "validation"),
        lambda: _mean_logits(caches, "target"),
    )
    add_family(
        "ensemble_probability_mean",
        seeds,
        "arithmetic_mean_probabilities_then_log",
        lambda: _mean_probability_scores(caches, "validation"),
        lambda: _mean_probability_scores(caches, "target"),
    )

    population_target_scores = [
        np.asarray(cache.target_scores)[target_population] for cache in caches
    ]
    return {
        "audit_status": "PASS",
        "step": "catcrops_backbone_posterior_diagnostic",
        "dataset": "CatCrops_2022_to_2023",
        "protocol": {
            "history": reference.metadata["history"],
            "target_mode": "exclude_same_id",
            "backbone_seeds": seeds,
            "n_target_population": len(target_population),
            "n_target_calibration": len(cal_full),
            "n_target_test": len(test),
            "split_seed": split_seed,
            "temperature": "one shared scalar across all 12 cutoffs",
            "target_test_use": "report_all_predeclared_variants_only; never fit or rank variants",
            "warning": (
                "target_temperature_diagnostic uses the target-calibration labels and therefore "
                "cannot be certified by LTT on that same sample unless temperature is included "
                "in a predeclared finite candidate family or an independent fit split is used"
            ),
        },
        "provenance": {
            "caches": [
                {
                    "seed": cache.seed,
                    "path": str(cache.path),
                    "checkpoint_sha256": cache.metadata["checkpoint_sha256"],
                    "completion_sha256": _sha256(cache.path / "completion.json"),
                }
                for cache in caches
            ],
            "exclude_protocol_split_sha256": reference.metadata["exclude_protocol_split_sha256"],
        },
        "seed_disagreement": {
            "source_validation": _pairwise_disagreement(
                [np.asarray(cache.validation_scores) for cache in caches]
            ),
            "target_population": _pairwise_disagreement(population_target_scores),
        },
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", action="append", nargs=2, metavar=("SEED", "PATH"), required=True
    )
    parser.add_argument("--n-cal", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    caches = [_load_cache(int(seed), Path(path)) for seed, path in args.cache]
    result = diagnose(caches, n_cal=args.n_cal, split_seed=args.split_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"status": "PASS", "output": str(args.output), "variants": len(result["variants"])}
        )
    )


if __name__ == "__main__":
    main()
