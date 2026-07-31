"""ProHOC complementary-probability fusion for multi-depth networks.

This module implements the ``compprob`` fusion variant described by ProHOC.
It consumes independently trained posterior heads from fine to coarse depth;
it does not turn a single leaf classifier into a multi-depth ProHOC model.
"""

from __future__ import annotations

import numpy as np


def _validate_levels(
    level_posteriors: list[np.ndarray] | tuple[np.ndarray, ...],
    parent_maps: list[np.ndarray] | tuple[np.ndarray, ...],
) -> list[np.ndarray]:
    levels = [np.asarray(values) for values in level_posteriors]
    if not levels or len(parent_maps) != len(levels) - 1:
        raise ValueError("one parent map is required between every adjacent level")
    samples = len(levels[0])
    for values in levels:
        if values.ndim != 2 or len(values) != samples or values.shape[1] < 1:
            raise ValueError("each level posterior must have shape [samples, nodes]")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("level posteriors must be finite and non-negative")
        if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("each level posterior must sum to one")
    for depth, mapping in enumerate(parent_maps):
        parent = np.asarray(mapping)
        if parent.shape != (levels[depth].shape[1],):
            raise ValueError("parent map length must equal the finer level width")
        if parent.dtype.kind not in "iu" or (parent < 0).any():
            raise ValueError("parent maps must contain non-negative integer indices")
        if (parent >= levels[depth + 1].shape[1]).any():
            raise ValueError("parent map points outside the coarser level")
        if len(np.unique(parent)) != levels[depth + 1].shape[1]:
            raise ValueError("every coarser node must have at least one child")
    return levels


def fuse_complementary_probabilities(
    level_posteriors: list[np.ndarray] | tuple[np.ndarray, ...],
    parent_maps: list[np.ndarray] | tuple[np.ndarray, ...],
    level_node_indices: list[np.ndarray] | tuple[np.ndarray, ...],
    node_count: int,
    *,
    root_index: int = 0,
    root_beta: float = 0.0,
) -> np.ndarray:
    """Fuse fine-to-coarse posteriors into one distribution over tree nodes.

    A coarse node receives the complementary mass not explained by its known
    children.  Products of independent depth posteriors make the result a
    proper distribution.  ``root_beta`` adds the paper's leaf-entropy root
    option; zero disables root rejection.
    """

    levels = _validate_levels(level_posteriors, parent_maps)
    if node_count < 1 or not 0 <= root_index < node_count:
        raise ValueError("root index must identify a node in the output")
    if root_beta < 0:
        raise ValueError("root_beta must be non-negative")
    if len(level_node_indices) != len(levels):
        raise ValueError("one node-index vector is required per posterior level")
    node_indices = [np.asarray(values) for values in level_node_indices]
    occupied: set[int] = {root_index}
    for posterior, indices in zip(levels, node_indices):
        if indices.shape != (posterior.shape[1],) or indices.dtype.kind not in "iu":
            raise ValueError("node-index vectors must match their posterior levels")
        current = set(map(int, indices))
        if current & occupied or min(current, default=0) < 0 or max(current, default=0) >= node_count:
            raise ValueError("level node indices must be unique, valid, and exclude root")
        occupied.update(current)

    # Probability of reaching every node from the coarsest classifier.
    path_probability: list[np.ndarray] = [np.empty(0)] * len(levels)
    path_probability[-1] = levels[-1].copy()
    for depth in reversed(range(len(levels) - 1)):
        parents = np.asarray(parent_maps[depth], dtype=np.int64)
        path_probability[depth] = (
            levels[depth] * path_probability[depth + 1][:, parents]
        )

    masses = [path_probability[0]]
    for depth in range(1, len(levels)):
        parents = np.asarray(parent_maps[depth - 1], dtype=np.int64)
        group_sum = np.zeros_like(levels[depth])
        for parent_index in range(levels[depth].shape[1]):
            group_sum[:, parent_index] = levels[depth - 1][:, parents == parent_index].sum(
                axis=1
            )
        masses.append(path_probability[depth] * np.clip(1.0 - group_sum, 0.0, 1.0))

    fused = np.zeros((len(levels[0]), node_count), dtype=np.float32)
    for indices, mass in zip(node_indices, masses):
        fused[:, indices] = mass
    if not np.allclose(fused.sum(axis=1), 1.0, atol=1e-4):
        raise RuntimeError("multi-depth hierarchy does not yield normalized ProHOC mass")

    if root_beta > 0:
        fine = levels[0]
        entropy = -(fine * np.log(fine + 1e-12)).sum(axis=1)
        root_score = root_beta * entropy
        normalizer = 1.0 + root_score
        fused /= normalizer[:, None]
        fused[:, root_index] = root_score / normalizer
    return fused
