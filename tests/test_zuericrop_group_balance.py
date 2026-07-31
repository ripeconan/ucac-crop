import numpy as np

from ptcr.audit_zuericrop_group_balance import fold_class_balance, group_split_integrity


def test_fold_class_balance_reports_missing_and_absent_classes() -> None:
    counts = np.array(
        [
            [10, 0, 0],
            [10, 2, 0],
            [10, 0, 0],
            [10, 2, 0],
            [10, 0, 0],
        ]
    )
    result = fold_class_balance(
        counts,
        np.arange(5),
        ["common", "sparse", "absent"],
        groups=np.arange(5),
    )
    assert result["classes_present_all_folds"] == 1
    assert result["missing_from_at_least_one_fold"] == ["sparse"]
    assert result["absent_globally"] == ["absent"]
    assert result["structurally_unable_to_cover_all_folds"] == ["sparse"]
    assert result["misses_folds_despite_at_least_five_supporting_groups"] == []
    assert result["classes"]["common"]["fold_patches"] == [1, 1, 1, 1, 1]


def test_fold_class_balance_identifies_avoidable_missing_fold() -> None:
    result = fold_class_balance(
        np.ones((5, 1)),
        np.array([0, 0, 1, 2, 3]),
        ["crop"],
        groups=np.arange(5),
    )
    assert result["structurally_unable_to_cover_all_folds"] == []
    assert result["misses_folds_despite_at_least_five_supporting_groups"] == ["crop"]
    assert result["classes"]["crop"]["supporting_groups"] == 5


def test_fold_class_balance_rejects_invalid_fold() -> None:
    try:
        fold_class_balance(np.ones((2, 1)), np.array([0, 5]), ["crop"])
    except ValueError as error:
        assert "outside" in str(error)
    else:
        raise AssertionError("out-of-range fold should fail")


def test_group_split_integrity_reports_crossing_components() -> None:
    result = group_split_integrity(np.array([0, 0, 1, 2]), np.array([10, 11, 10, 12]), fold_count=3)
    assert result["connected_components"] == 3
    assert result["cross_fold_components"] == 1
    assert result["cross_fold_component_ids"] == [10]
