"""Build a frozen target-adaptation transform and hierarchy without test use."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from ptcr.catcrops_data import build_catcrops_protocol
from ptcr.confusion_tree import build_confusion_tree, save_tree_artifact, tree_fingerprint
from ptcr.diagnose_catcrops_posterior import EPS, _load_cache
from ptcr.eval_occupancy_ltt import _indices_sha256, _parcel_ids_hash, three_way_partition

VARIANTS = ("target_tree_only", "target_temperature_prior_tree")


def transform_scores(scores: np.ndarray, temperature: float, logit_bias: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32) / np.float32(temperature)
    values = values + np.asarray(logit_bias, dtype=np.float32)
    shifted = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def fit_temperature_with_bias(
    scores: np.ndarray, labels: np.ndarray, logit_bias: np.ndarray
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=np.int64)

    def objective(log_temperature: float) -> float:
        posterior = transform_scores(scores, float(np.exp(log_temperature)), logit_bias)
        flat = posterior.reshape(-1, posterior.shape[-1])
        repeated = np.repeat(labels, posterior.shape[1])
        return float(-np.log(np.clip(flat[np.arange(len(flat)), repeated], EPS, 1.0)).mean())

    result = minimize_scalar(
        objective,
        bounds=(-3.0, 3.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    if not result.success:
        raise RuntimeError(f"temperature fit failed: {result.message}")
    return float(np.exp(result.x)), float(result.fun)


def build_artifact(
    *,
    seed: int,
    cache_path: Path,
    packed_root: Path,
    variant: str,
    n_adapt: int,
    n_cert: int,
    split_seed: int,
    output: Path,
) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown adaptation variant: {variant}")
    cache = _load_cache(seed, cache_path)
    population = np.flatnonzero(cache.target_mask)
    target_scores = np.asarray(cache.target_scores)[population]
    target_labels = np.asarray(cache.target_labels, dtype=np.int64)[population]
    adapt_idx, cert_idx, test_idx = three_way_partition(
        len(population), n_adapt, n_cert, split_seed
    )
    classes = target_scores.shape[-1]
    if variant == "target_tree_only":
        temperature = 1.0
        fit_nll = None
        logit_bias = np.zeros(classes, dtype=np.float32)
        source_prior = None
        target_prior = None
    else:
        alpha = 1.0
        source_counts = np.bincount(cache.validation_labels, minlength=classes).astype(np.float64)
        target_counts = np.bincount(target_labels[adapt_idx], minlength=classes).astype(np.float64)
        source_prior_values = (source_counts + alpha) / (source_counts.sum() + alpha * classes)
        target_prior_values = (target_counts + alpha) / (target_counts.sum() + alpha * classes)
        logit_bias = np.log(target_prior_values / source_prior_values).astype(np.float32)
        logit_bias -= logit_bias.mean()
        temperature, fit_nll = fit_temperature_with_bias(
            target_scores[adapt_idx], target_labels[adapt_idx], logit_bias
        )
        source_prior = source_prior_values.tolist()
        target_prior = target_prior_values.tolist()
    posterior = transform_scores(target_scores[adapt_idx], temperature, logit_bias)
    tree = build_confusion_tree(posterior, target_labels[adapt_idx], early_fraction=0.5)

    protocol = build_catcrops_protocol(
        packed_root, validation_fraction=0.2, seed=42, target_mode="exclude_same_id"
    )
    if len(protocol.test_indices) != len(population):
        raise ValueError("cache target mask and exclude-same-id protocol have different sizes")
    packed_labels = np.load(packed_root / "labels.npy", mmap_mode="r")
    class_to_index = {int(value): index for index, value in enumerate(protocol.classes)}
    expected_labels = np.asarray(
        [class_to_index[int(value)] for value in packed_labels[protocol.test_indices]],
        dtype=np.int64,
    )
    if not np.array_equal(expected_labels, target_labels):
        raise ValueError("cache and packed target labels are not aligned")
    regions = np.load(packed_root / "regions.npy", mmap_mode="r")[protocol.test_indices].astype(str)
    parcels = np.load(packed_root / "parcel_ids.npy", mmap_mode="r")[protocol.test_indices].astype(
        str
    )
    cluster_ids = np.char.add(np.char.add(regions, "::"), parcels)
    if len(np.unique(cluster_ids)) != len(cluster_ids):
        raise ValueError("target population contains duplicate parcel clusters")

    metadata: dict[str, Any] = {
        "format_version": 1,
        "dataset": "CatCrops_2022_to_2023",
        "scope": "adaptation_only_no_certification_or_test_labels",
        "backbone_seed": seed,
        "variant": variant,
        "split_seed": split_seed,
        "n_adapt": len(adapt_idx),
        "n_cert": len(cert_idx),
        "n_test": len(test_idx),
        "adapt_indices_sha256": _indices_sha256(adapt_idx),
        "cert_indices_sha256": _indices_sha256(cert_idx),
        "test_indices_sha256": _indices_sha256(test_idx),
        "adapt_parcel_ids_hash": _parcel_ids_hash(cluster_ids[adapt_idx].tolist()),
        "temperature": temperature,
        "temperature_fit_nll": fit_nll,
        "logit_bias": logit_bias.tolist(),
        "source_prior": source_prior,
        "target_adaptation_prior": target_prior,
        "source_checkpoint_sha256": cache.metadata["checkpoint_sha256"],
        "exclude_protocol_split_sha256": cache.metadata["exclude_protocol_split_sha256"],
        "tree_fingerprint": tree_fingerprint(tree),
    }
    save_tree_artifact(output, tree, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--n-adapt", type=int, default=1500)
    parser.add_argument("--n-cert", type=int, default=3500)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_artifact(
        seed=args.seed,
        cache_path=args.cache,
        packed_root=args.packed_root,
        variant=args.variant,
        n_adapt=args.n_adapt,
        n_cert=args.n_cert,
        split_seed=args.split_seed,
        output=args.output,
    )
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
