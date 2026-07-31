from __future__ import annotations

import numpy as np

from ptcr.confusion_tree import FlatLabelTree
from ptcr.diagnose_catcrops_tree_stability import tree_clade_similarity


def _tree(descendants: np.ndarray) -> FlatLabelTree:
    return FlatLabelTree(
        n_classes=3,
        n_nodes=len(descendants),
        parent=np.asarray([-1, 0, 1, 1, 0, 0], dtype=np.int32),
        children=((1, 4, 5), (2, 3), (), (), (), ()),
        descendants=descendants,
        information_coverage=np.zeros(len(descendants), dtype=np.float32),
        leaf_indices=np.asarray([3, 4, 5]),
    )


def test_tree_clade_similarity_identical() -> None:
    descendants = np.asarray(
        [
            [1, 1, 1],
            [1, 1, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 1],
        ],
        dtype=bool,
    )
    result = tree_clade_similarity(_tree(descendants), _tree(descendants.copy()))
    assert result["jaccard"] == 1.0
    assert result["symmetric_difference"] == 0


def test_tree_clade_similarity_detects_changed_group() -> None:
    left = np.asarray(
        [[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]],
        dtype=bool,
    )
    right = left.copy()
    right[1] = [1, 0, 1]
    result = tree_clade_similarity(_tree(left), _tree(right))
    assert result["jaccard"] == 0.0
    assert result["symmetric_difference"] == 2
