import numpy as np

from ptcr.rebalance_zuericrop_group_split import assign_balanced_group_folds


def test_balanced_group_folds_cover_feasible_classes_and_preserve_groups() -> None:
    groups = np.repeat(np.arange(10), 2)
    counts = np.zeros((20, 2), dtype=np.int64)
    counts[:, 0] = 10
    counts[np.isin(groups, np.arange(5)), 1] = 1

    assignment, metadata = assign_balanced_group_folds(counts, groups, folds=5, time_limit=30)

    assert np.bincount(assignment, minlength=5).tolist() == [4, 4, 4, 4, 4]
    assert set(assignment[counts[:, 1] > 0]) == set(range(5))
    assert metadata["classes_constrained_to_all_folds"] == 2
    for group in np.unique(groups):
        assert len(np.unique(assignment[groups == group])) == 1


def test_balanced_group_folds_rejects_negative_counts() -> None:
    try:
        assign_balanced_group_folds(np.array([[-1], [1]]), np.arange(2), folds=2)
    except ValueError as error:
        assert "non-negative" in str(error)
    else:
        raise AssertionError("negative pixel counts should fail")


def test_balanced_group_folds_spread_structurally_limited_class() -> None:
    counts = np.ones((10, 2), dtype=np.int64)
    counts[3:, 1] = 0
    assignment, metadata = assign_balanced_group_folds(
        counts, np.arange(10), folds=5, time_limit=30
    )
    assert len(np.unique(assignment[:3])) == 3
    assert metadata["structurally_limited_classes"] == 1
