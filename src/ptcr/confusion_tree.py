"""Source-only phenology confusion trees for CatCrops-style flat labels.

Internal nodes are statistical early-season confusion groups, not a botanical
taxonomy.  The tree is frozen from source validation only and must be paired
with same-tree HSC baselines in any claim.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class FlatLabelTree:
    """A tree over classifier leaves with ROOT=0 and leaves at the end."""

    n_classes: int
    n_nodes: int
    parent: np.ndarray  # [n_nodes], -1 for root
    children: tuple[tuple[int, ...], ...]
    descendants: np.ndarray  # [n_nodes, n_classes] bool
    information_coverage: np.ndarray  # [n_nodes]
    leaf_indices: np.ndarray  # [n_classes]

    @property
    def depths(self) -> np.ndarray:
        # Parents can carry a higher node id than their children (scipy linkage
        # numbers internals bottom-up), so a single index-ordered pass
        # under-estimates depth.  Iterate to a fixed point instead.
        depth = np.zeros(self.n_nodes, dtype=np.int16)
        parent = np.asarray(self.parent, dtype=np.int64)
        for _ in range(self.n_nodes):
            updated = depth[parent] + 1
            updated[0] = 0
            if np.array_equal(updated, depth):
                break
            depth = updated
        return depth

    def node_probabilities(self, posterior: np.ndarray) -> np.ndarray:
        if posterior.ndim != 2 or posterior.shape[1] != self.n_classes:
            raise ValueError("posterior shape mismatch")
        probs = posterior @ self.descendants.T.astype(posterior.dtype)
        probs[:, 0] = 1.0
        return probs

    def children_of(self, node: int) -> tuple[int, ...]:
        return self.children[int(node)]


def _class_prototypes(posterior: np.ndarray, labels: np.ndarray, early_times: int) -> np.ndarray:
    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    n_classes = values.shape[2]
    early = values[:, : max(1, early_times)]
    prototypes = np.zeros((n_classes, n_classes), dtype=np.float64)
    counts = np.zeros(n_classes, dtype=np.float64)
    for class_index in range(n_classes):
        mask = targets == class_index
        if not mask.any():
            prototypes[class_index] = 1.0 / n_classes
            counts[class_index] = 0
            continue
        prototypes[class_index] = early[mask].mean(axis=(0, 1))
        counts[class_index] = float(mask.sum())
    # renormalize
    prototypes = np.clip(prototypes, 1e-12, None)
    prototypes /= prototypes.sum(axis=1, keepdims=True)
    return prototypes


def _distance_matrix(prototypes: np.ndarray) -> np.ndarray:
    # Cosine distance between class prototypes.
    norm = np.linalg.norm(prototypes, axis=1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    unit = prototypes / norm
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    # Numerical symmetry.
    dist = 0.5 * (dist + dist.T)
    return dist


def build_confusion_tree(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    early_fraction: float = 0.5,
    method: str = "average",
) -> FlatLabelTree:
    """Agglomerative tree from early-season class prototypes (source val only)."""

    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 3 or targets.shape != (values.shape[0],):
        raise ValueError("posterior/labels shape mismatch")
    n_classes = values.shape[2]
    if n_classes < 2:
        raise ValueError("need at least two classes")
    early_times = max(1, int(np.ceil(early_fraction * values.shape[1])))
    prototypes = _class_prototypes(values, targets, early_times)
    dist = _distance_matrix(prototypes)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method=method)
    # Map scipy cluster ids to our node ids. Leaves 0..C-1 stay class ids temporarily.
    # We will rebuild nodes as: 0=ROOT, then internal nodes, then leaf mirrors.
    # Simpler construction: binary hierarchy from linkage directly.
    # linkage rows: [left, right, dist, count] with indices <n_classes for leaves.
    n_internal = link.shape[0]
    # Nodes: 0=ROOT, 1..n_internal = internal (bottom-up), then leaves.
    # Actually put leaves at end for information_coverage=1 convention used elsewhere.
    # Layout: ROOT=0, internals=1..n_internal, leaves=n_internal+1..n_internal+n_classes
    n_nodes = 1 + n_internal + n_classes
    parent = np.full(n_nodes, -1, dtype=np.int32)
    children_lists: list[list[int]] = [[] for _ in range(n_nodes)]
    leaf_indices = np.arange(1 + n_internal, n_nodes, dtype=np.int32)

    def scipy_to_ours(index: int) -> int:
        if index < n_classes:
            return int(leaf_indices[index])
        # scipy internal id: n_classes .. n_classes+n_internal-1
        internal = index - n_classes  # 0..n_internal-1
        return 1 + internal

    for i, row in enumerate(link):
        left, right = int(row[0]), int(row[1])
        node = 1 + i
        l = scipy_to_ours(left)
        r = scipy_to_ours(right)
        parent[l] = node
        parent[r] = node
        children_lists[node] = [l, r]

    # Top internal node is 1 + n_internal - 1 = n_internal
    top = n_internal
    parent[top] = 0
    children_lists[0] = [top]

    descendants = np.zeros((n_nodes, n_classes), dtype=bool)
    for class_index, leaf in enumerate(leaf_indices):
        node = int(leaf)
        while node >= 0:
            descendants[node, class_index] = True
            node = int(parent[node]) if parent[node] >= 0 else -1
    descendants[0, :] = True

    counts = descendants.sum(axis=1).astype(np.float64)
    information = np.zeros(n_nodes, dtype=np.float32)
    nonempty = counts > 0
    information[nonempty] = 1.0 - np.log2(np.maximum(counts[nonempty], 1.0)) / np.log2(n_classes)
    information[leaf_indices] = 1.0
    information[0] = 0.0

    children = tuple(tuple(sorted(set(ch))) for ch in children_lists)
    return FlatLabelTree(
        n_classes=n_classes,
        n_nodes=n_nodes,
        parent=parent,
        children=children,
        descendants=descendants,
        information_coverage=information,
        leaf_indices=leaf_indices,
    )


def tree_fingerprint(tree: FlatLabelTree) -> dict[str, object]:
    return {
        "n_classes": tree.n_classes,
        "n_nodes": tree.n_nodes,
        "parent_sha16": __import__("hashlib").sha256(tree.parent.tobytes()).hexdigest()[:16],
        "desc_sha16": __import__("hashlib")
        .sha256(np.packbits(tree.descendants, axis=1).tobytes())
        .hexdigest()[:16],
    }


def save_tree_artifact(path: Path, tree: FlatLabelTree, metadata: dict[str, Any]) -> None:
    """Persist one hierarchy without pickle so training and LTT share it exactly."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.npz")
    np.savez_compressed(
        temporary,
        parent=np.asarray(tree.parent, dtype=np.int32),
        descendants=np.asarray(tree.descendants, dtype=bool),
        information_coverage=np.asarray(tree.information_coverage, dtype=np.float32),
        leaf_indices=np.asarray(tree.leaf_indices, dtype=np.int32),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    temporary.replace(path)


def load_tree_artifact(path: Path) -> tuple[FlatLabelTree, dict[str, Any]]:
    """Load and structurally validate a hierarchy artifact."""

    with np.load(Path(path), allow_pickle=False) as artifact:
        parent = np.asarray(artifact["parent"], dtype=np.int32)
        descendants = np.asarray(artifact["descendants"], dtype=bool)
        information = np.asarray(artifact["information_coverage"], dtype=np.float32)
        leaf_indices = np.asarray(artifact["leaf_indices"], dtype=np.int32)
        metadata = json.loads(str(artifact["metadata_json"].item()))
    n_nodes, n_classes = descendants.shape
    if parent.shape != (n_nodes,) or information.shape != (n_nodes,):
        raise ValueError("tree artifact array shapes are inconsistent")
    if len(leaf_indices) != n_classes or parent[0] != -1:
        raise ValueError("tree artifact root/leaves are invalid")
    children_lists: list[list[int]] = [[] for _ in range(n_nodes)]
    for node in range(1, n_nodes):
        ancestor = int(parent[node])
        if ancestor < 0 or ancestor >= n_nodes:
            raise ValueError("tree artifact has an invalid parent")
        children_lists[ancestor].append(node)
    tree = FlatLabelTree(
        n_classes=n_classes,
        n_nodes=n_nodes,
        parent=parent,
        children=tuple(tuple(children) for children in children_lists),
        descendants=descendants,
        information_coverage=information,
        leaf_indices=leaf_indices,
    )
    expected = metadata.get("tree_fingerprint")
    if expected is not None and tree_fingerprint(tree) != expected:
        raise ValueError("tree artifact fingerprint does not match its metadata")
    return tree, metadata
