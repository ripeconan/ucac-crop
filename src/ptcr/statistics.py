"""Statistical utilities shared by PTCR strategy comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np


def paired_cluster_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    clusters: np.ndarray,
    *,
    replicates: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap a paired mean difference by resampling whole clusters.

    Samples remain paired within a parcel/geographic cluster.  Replicates are
    weighted by the number of observations in each resampled cluster, matching
    the sample-level estimand while preserving within-cluster dependence.
    """

    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    clusters = np.asarray(clusters)
    if candidate.ndim != 1 or candidate.shape != baseline.shape:
        raise ValueError("candidate and baseline must be matching one-dimensional arrays")
    if clusters.shape != candidate.shape:
        raise ValueError("clusters must match the paired observations")
    if not len(candidate):
        raise ValueError("bootstrap requires at least one observation")
    if not np.isfinite(candidate).all() or not np.isfinite(baseline).all():
        raise ValueError("paired observations must be finite")
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one")

    difference = candidate - baseline
    unique, inverse = np.unique(clusters, return_inverse=True)
    cluster_sums = np.bincount(inverse, weights=difference)
    cluster_counts = np.bincount(inverse)
    generator = np.random.default_rng(seed)
    cluster_types, type_multiplicity = np.unique(
        np.stack([cluster_sums, cluster_counts], axis=1),
        axis=0,
        return_counts=True,
    )
    # Resampling cluster identities is exactly equivalent to drawing counts of
    # identical (sum, size) cluster types.  Policy-score differences usually
    # have only a few dozen distinct types, so this removes billions of
    # redundant random-index draws without changing the bootstrap estimand.
    if len(cluster_types) <= 4096 and replicates * len(cluster_types) <= 50_000_000:
        draws = generator.multinomial(
            len(unique), type_multiplicity / len(unique), size=replicates
        )
        estimates = (draws @ cluster_types[:, 0]) / (draws @ cluster_types[:, 1])
        sampling_method = "exact_multinomial_cluster_types"
    else:
        estimates = np.empty(replicates, dtype=np.float64)
        for replicate in range(replicates):
            sampled = generator.integers(0, len(unique), size=len(unique))
            estimates[replicate] = (
                cluster_sums[sampled].sum() / cluster_counts[sampled].sum()
            )
        sampling_method = "exact_cluster_indices"
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha])
    return {
        "mean_difference": float(difference.mean()),
        "confidence": confidence,
        "lower": float(lower),
        "upper": float(upper),
        "replicates": replicates,
        "clusters": len(unique),
        "samples": len(candidate),
        "seed": seed,
        "sampling_method": sampling_method,
        "unique_cluster_types": len(cluster_types),
    }
