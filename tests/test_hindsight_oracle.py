import numpy as np

from ptcr.evaluate_hindsight_oracle import (
    cat_hindsight_trajectory,
    hcat_hindsight_trajectory,
)
from ptcr.hsc import HcatHierarchy


def test_cat_hindsight_publishes_first_correct_leaf_and_holds() -> None:
    leaf = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 0]])
    labels = np.array([1, 1, 1])
    expected = np.array([[2, 2, 2], [0, 2, 2], [0, 0, 0]])
    np.testing.assert_array_equal(cat_hindsight_trajectory(leaf, labels), expected)


def test_hcat_hindsight_can_hold_then_descend_without_jumping() -> None:
    hierarchy = HcatHierarchy.from_classes(("3301010101", "3301010102", "3302000000"))
    targets = hierarchy.encode_targets(["3301010101"])
    # Wrong sibling first still supports the shared ancestors; the exact leaf
    # becomes available later and is then held through a subsequent mismatch.
    leaf = np.array([[1, 0, 2]])
    trajectory = hcat_hindsight_trajectory(hierarchy, leaf, targets)
    assert hierarchy.depths[trajectory[0, 0]] > 0
    assert trajectory[0, 1] == hierarchy.leaf_indices[0]
    assert trajectory[0, 2] == trajectory[0, 1]
    assert targets.correct_nodes[0, trajectory].all()
