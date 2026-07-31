"""Hierarchical selective-classification utilities for HCAT label sets.

These are Stage 0 baselines.  They deliberately operate on a fixed leaf
posterior and must not be presented as the proposed PTCR method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptcr.hcat import hcat_path

ROOT = "ROOT"


@dataclass(frozen=True)
class EncodedTargets:
    """Target paths expressed against a source-supported HCAT hierarchy."""

    correct_nodes: np.ndarray
    deepest_supported: np.ndarray
    source_unseen: np.ndarray


@dataclass(frozen=True)
class HcatHierarchy:
    """A pruned HCAT tree whose classifier labels are terminal pseudo-leaves.

    Some observed HCAT labels are also ancestors of more specific observed
    labels.  Representing every classifier class as ``leaf:<code>`` preserves
    mutual exclusivity while retaining the agricultural parent path.
    """

    classes: tuple[str, ...]
    nodes: tuple[str, ...]
    parent: np.ndarray
    descendants: np.ndarray
    information_coverage: np.ndarray

    @classmethod
    def from_classes(cls, classes: tuple[str, ...]) -> HcatHierarchy:
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError("classes must contain at least two unique HCAT labels")
        taxonomy = sorted({node for code in classes for node in hcat_path(code)})
        leaf_nodes = [f"leaf:{code}" for code in classes]
        nodes = (ROOT, *taxonomy, *leaf_nodes)
        node_to_index = {node: index for index, node in enumerate(nodes)}
        parent = np.full(len(nodes), -1, dtype=np.int32)

        for node in taxonomy:
            path = hcat_path(node)
            parent_name = ROOT if len(path) == 1 else path[-2]
            parent[node_to_index[node]] = node_to_index[parent_name]
        for code in classes:
            parent[node_to_index[f"leaf:{code}"]] = node_to_index[hcat_path(code)[-1]]

        descendants = np.zeros((len(nodes), len(classes)), dtype=bool)
        descendants[0, :] = True
        for class_index, code in enumerate(classes):
            for node in hcat_path(code):
                descendants[node_to_index[node], class_index] = True
            descendants[node_to_index[f"leaf:{code}"], class_index] = True

        counts = descendants.sum(axis=1)
        information = np.zeros(len(nodes), dtype=np.float32)
        nonempty = counts > 0
        information[nonempty] = 1.0 - np.log2(counts[nonempty]) / np.log2(len(classes))
        information[[node_to_index[name] for name in leaf_nodes]] = 1.0
        return cls(classes, nodes, parent, descendants, information)

    @property
    def leaf_indices(self) -> np.ndarray:
        offset = len(self.nodes) - len(self.classes)
        return np.arange(offset, len(self.nodes), dtype=np.int32)

    @property
    def depths(self) -> np.ndarray:
        depth = np.zeros(len(self.nodes), dtype=np.int16)
        for node in range(1, len(self.nodes)):
            depth[node] = depth[int(self.parent[node])] + 1
        return depth

    def encode_targets(self, codes: tuple[str, ...] | list[str]) -> EncodedTargets:
        """Encode seen and source-unseen target labels without inventing leaves."""

        node_to_index = {node: index for index, node in enumerate(self.nodes)}
        correct = np.zeros((len(codes), len(self.nodes)), dtype=bool)
        correct[:, 0] = True
        deepest = np.zeros(len(codes), dtype=np.int32)
        unseen = np.empty(len(codes), dtype=bool)
        source_classes = set(self.classes)
        for row, code in enumerate(codes):
            unseen[row] = code not in source_classes
            for node in hcat_path(code):
                index = node_to_index.get(node)
                if index is not None:
                    correct[row, index] = True
                    deepest[row] = index
            leaf = node_to_index.get(f"leaf:{code}")
            if leaf is not None:
                correct[row, leaf] = True
                deepest[row] = leaf
        return EncodedTargets(correct, deepest, unseen)

    def node_probabilities(self, posterior: np.ndarray) -> np.ndarray:
        if posterior.ndim != 2 or posterior.shape[1] != len(self.classes):
            raise ValueError(f"expected [samples, {len(self.classes)}] posterior")
        probabilities = posterior @ self.descendants.T.astype(posterior.dtype)
        probabilities[:, 0] = 1.0
        return probabilities

    def climbing(
        self,
        posterior: np.ndarray,
        threshold: float,
        probabilities: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply the NeurIPS 2024 Climbing inference rule."""
        if probabilities is None:
            probabilities = self.node_probabilities(posterior)
        predicted_classes = posterior.argmax(axis=1)
        node_to_index = {node: index for index, node in enumerate(self.nodes)}
        candidates: list[list[int]] = []
        for class_index in range(len(self.classes)):
            code = self.classes[class_index]
            candidates.append(
                [node_to_index[node] for node in [f"leaf:{code}", *reversed(hcat_path(code)), ROOT]]
            )
        width = max(map(len, candidates))
        paths = np.zeros((len(candidates), width), dtype=np.int32)
        for class_index, path in enumerate(candidates):
            paths[class_index, : len(path)] = path
        selected_paths = paths[predicted_classes]
        path_probability = probabilities[
            np.arange(len(probabilities))[:, None], selected_paths
        ]
        first_eligible = (path_probability >= threshold).argmax(axis=1)
        predictions = selected_paths[np.arange(len(probabilities)), first_eligible]
        return predictions.astype(np.int32)

    def max_coverage(
        self,
        posterior: np.ndarray,
        threshold: float,
        probabilities: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select the most informative node whose descendant mass clears theta."""
        if probabilities is None:
            probabilities = self.node_probabilities(posterior)
        eligible = probabilities >= threshold
        depth = np.zeros(len(self.nodes), dtype=np.float32)
        for node in range(1, len(self.nodes)):
            depth[node] = depth[int(self.parent[node])] + 1
        # A pruned taxonomy can contain unary semantic levels with identical
        # descendant sets.  Prefer the deeper named level in that exact tie.
        score = self.information_coverage + 1e-6 * depth
        coverage = np.where(eligible, score[None, :], -1.0)
        best_coverage = coverage.max(axis=1, keepdims=True)
        tied = coverage == best_coverage
        tied_probability = np.where(tied, probabilities, -1.0)
        return tied_probability.argmax(axis=1).astype(np.int32)

    def metrics(self, predictions: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        if predictions.shape != labels.shape:
            raise ValueError("predictions and labels must have the same shape")
        correct = self.descendants[predictions, labels]
        return {
            "ancestor_accuracy": float(correct.mean()),
            "wrong_branch_rate": float(1.0 - correct.mean()),
            "information_coverage": float(self.information_coverage[predictions].mean()),
        }

    def open_metrics(
        self, predictions: np.ndarray, targets: EncodedTargets
    ) -> dict[str, float | int]:
        """Evaluate predictions when target leaves need not exist in source labels."""

        if predictions.shape != targets.deepest_supported.shape:
            raise ValueError("predictions and encoded targets must have the same length")
        rows = np.arange(len(predictions))
        correct = targets.correct_nodes[rows, predictions]
        information = self.information_coverage[predictions]
        reachable = self.information_coverage[targets.deepest_supported]
        normalized = np.divide(
            correct * information,
            reachable,
            out=np.zeros_like(information, dtype=np.float32),
            where=reachable > 0,
        )
        normalized[reachable <= 0] = correct[reachable <= 0]
        normalized = np.minimum(normalized, 1.0)
        result: dict[str, float | int] = {
            "ancestor_accuracy": float(correct.mean()),
            "wrong_branch_rate": float(1.0 - correct.mean()),
            "information_coverage": float(information.mean()),
            "correct_information": float((correct * information).mean()),
            "reachable_information": float(reachable.mean()),
            "normalized_reachable_information": float(normalized.mean()),
            "deepest_supported_accuracy": float(
                (predictions == targets.deepest_supported).mean()
            ),
            "source_unseen_fraction": float(targets.source_unseen.mean()),
        }
        for name, mask in (
            ("source_seen", ~targets.source_unseen),
            ("source_unseen", targets.source_unseen),
        ):
            if not mask.any():
                continue
            result[f"{name}_samples"] = int(mask.sum())
            result[f"{name}_ancestor_accuracy"] = float(correct[mask].mean())
            result[f"{name}_wrong_branch_rate"] = float(1.0 - correct[mask].mean())
            result[f"{name}_correct_information"] = float(
                (correct[mask] * information[mask]).mean()
            )
            result[f"{name}_normalized_reachable_information"] = float(
                normalized[mask].mean()
            )
            result[f"{name}_deepest_supported_accuracy"] = float(
                (predictions[mask] == targets.deepest_supported[mask]).mean()
            )
        return result


def monotone_tree_projection(
    hierarchy: HcatHierarchy, static_predictions: np.ndarray
) -> np.ndarray:
    """Project trajectories onto hold-or-descend paths with minimum tree distance.

    This is a deliberately simple, globally optimal post-processing baseline.
    It minimizes the sum of undirected tree distances to the independently
    selected HSC nodes; ties prefer the more informative terminal node.
    """
    if static_predictions.ndim != 2:
        raise ValueError("static_predictions must have shape [samples, time]")
    samples, steps = static_predictions.shape
    nodes = len(hierarchy.nodes)

    ancestors = np.zeros((nodes, nodes), dtype=bool)
    depth = np.zeros(nodes, dtype=np.int16)
    ancestors[0, 0] = True
    for node in range(1, nodes):
        parent = int(hierarchy.parent[node])
        ancestors[node] = ancestors[parent]
        ancestors[node, node] = True
        depth[node] = depth[parent] + 1
    lca_depth = np.empty((nodes, nodes), dtype=np.int16)
    for left in range(nodes):
        common = ancestors[left][None, :] & ancestors
        lca_depth[left] = (common * depth[None, :]).max(axis=1)
    distance = depth[:, None] + depth[None, :] - 2 * lca_depth

    emission = distance[static_predictions[:, 0]].astype(np.float32)
    dynamic = emission - 1e-6 * hierarchy.information_coverage[None, :]
    backpointers: list[np.ndarray] = []
    for step in range(1, steps):
        best_cost = np.empty_like(dynamic)
        best_source = np.empty((samples, nodes), dtype=np.int32)
        best_cost[:, 0] = dynamic[:, 0]
        best_source[:, 0] = 0
        for node in range(1, nodes):
            parent = int(hierarchy.parent[node])
            use_self = dynamic[:, node] <= best_cost[:, parent]
            best_cost[:, node] = np.where(use_self, dynamic[:, node], best_cost[:, parent])
            best_source[:, node] = np.where(use_self, node, best_source[:, parent])
        emission = distance[static_predictions[:, step]].astype(np.float32)
        dynamic = best_cost + emission - 1e-6 * hierarchy.information_coverage[None, :]
        backpointers.append(best_source)

    path = np.empty_like(static_predictions, dtype=np.int32)
    path[:, -1] = dynamic.argmin(axis=1)
    rows = np.arange(samples)
    for step in range(steps - 1, 0, -1):
        path[:, step - 1] = backpointers[step - 1][rows, path[:, step]]
    return path
