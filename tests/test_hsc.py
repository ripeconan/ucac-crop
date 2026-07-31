import numpy as np

from ptcr.evaluate_hsc import _trajectory_metrics
from ptcr.hsc import HcatHierarchy, monotone_tree_projection

CLASSES = ("3301010401", "3301010402", "3301020100")


def test_climbing_returns_shared_ancestor_when_leaf_is_uncertain() -> None:
    hierarchy = HcatHierarchy.from_classes(CLASSES)
    posterior = np.array([[0.45, 0.40, 0.15]], dtype=np.float32)
    prediction = hierarchy.climbing(posterior, threshold=0.8)
    assert hierarchy.nodes[prediction[0]] == "3301010400"
    assert hierarchy.metrics(prediction, np.array([1]))["ancestor_accuracy"] == 1.0


def test_max_coverage_prefers_smallest_confident_subtree() -> None:
    hierarchy = HcatHierarchy.from_classes(CLASSES)
    posterior = np.array([[0.45, 0.40, 0.15]], dtype=np.float32)
    prediction = hierarchy.max_coverage(posterior, threshold=0.8)
    assert hierarchy.nodes[prediction[0]] == "3301010400"


def test_monotone_projection_never_changes_branch() -> None:
    hierarchy = HcatHierarchy.from_classes(CLASSES)
    node = {name: index for index, name in enumerate(hierarchy.nodes)}
    static = np.array(
        [[node["3301010400"], node["leaf:3301010401"], node["leaf:3301020100"]]]
    )
    projected = monotone_tree_projection(hierarchy, static)
    for earlier, later in zip(projected[0, :-1], projected[0, 1:]):
        cursor = int(later)
        ancestors = {cursor}
        while hierarchy.parent[cursor] >= 0:
            cursor = int(hierarchy.parent[cursor])
            ancestors.add(cursor)
        assert int(earlier) in ancestors


def test_open_targets_return_deepest_source_supported_ancestor() -> None:
    hierarchy = HcatHierarchy.from_classes(("3301010401", "3301030000"))
    targets = hierarchy.encode_targets(["3301010402", "3301030000"])
    node_to_index = {node: index for index, node in enumerate(hierarchy.nodes)}
    assert targets.source_unseen.tolist() == [True, False]
    assert targets.deepest_supported[0] == node_to_index["3301010400"]
    assert targets.deepest_supported[1] == node_to_index["leaf:3301030000"]

    predictions = np.array(
        [node_to_index["3301010400"], node_to_index["leaf:3301030000"]]
    )
    metrics = hierarchy.open_metrics(predictions, targets)
    assert metrics["ancestor_accuracy"] == 1.0
    assert metrics["deepest_supported_accuracy"] == 1.0
    assert metrics["source_unseen_fraction"] == 0.5
    assert metrics["source_unseen_ancestor_accuracy"] == 1.0
    assert metrics["source_seen_deepest_supported_accuracy"] == 1.0


def test_time_to_depth_requires_depth_to_remain_correct() -> None:
    hierarchy = HcatHierarchy.from_classes(CLASSES)
    nodes = {name: index for index, name in enumerate(hierarchy.nodes)}
    predictions = np.array(
        [[nodes["leaf:3301010401"], nodes["ROOT"], nodes["ROOT"]]]
    )
    metrics = _trajectory_metrics(hierarchy, predictions, np.array([0]), [1, 2, 3])
    leaf_depth = str(int(hierarchy.depths[nodes["leaf:3301010401"]]))
    assert metrics["branch_contradictions"] == 1
    assert metrics["branch_contradiction_fraction"] == 0.5
    assert metrics["time_to_depth"][leaf_depth]["reached_fraction"] == 0.0
    assert metrics["time_to_depth"][leaf_depth]["median_cutoff_day"] is None
