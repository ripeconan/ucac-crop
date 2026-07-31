import numpy as np

from ptcr.split_zuericrop_groups import assign_group_folds, connected_components


def test_connected_components_merge_transitive_shared_instances() -> None:
    groups = connected_components([[1, 2], [2, 3], [4], [3, 5], []])
    assert groups[0] == groups[1] == groups[3]
    assert groups[2] != groups[0]
    assert groups[4] != groups[0]


def test_stratified_folds_never_split_a_component() -> None:
    labels = np.tile(np.array([0, 1]), 10)
    groups = np.repeat(np.arange(10), 2)
    assignment = assign_group_folds(labels, groups, folds=5, seed=42)
    assert set(assignment) == set(range(5))
    for group in np.unique(groups):
        assert len(np.unique(assignment[groups == group])) == 1
