import numpy as np

from ptcr.prepare_zuericrop_geo_split import derive_patch_purged_split, official_fold_assignment


def test_official_fold_assignment_matches_upstream_integer_boundaries() -> None:
    assert official_fold_assignment(11).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]


def test_patch_purge_removes_only_patches_containing_cross_strip_id() -> None:
    # Ten patches, two per strip. ID 7 crosses strips 0/1 through patches 0/2.
    # Patch 1 shares a same-strip ID with patch 0 but must remain: purging the
    # whole transitive component would over-delete it.
    instances = np.zeros((10, 2, 2, 1), dtype=np.int32)
    instances[0, ..., 0] = np.array([[7, 8], [0, 0]])
    instances[1, ..., 0] = 8
    instances[2, ..., 0] = 7
    for index in range(3, 10):
        instances[index, ..., 0] = 100 + index
    split = derive_patch_purged_split(
        instances, expected_cross_ids=1, expected_purged_patches=2
    )
    assert split["purged_sample_index"].tolist() == [0, 2]
    assert 1 in split["sample_index"]
    assert len(split["sample_index"]) == 8
    for component in np.unique(split["component_id"]):
        assert np.unique(split["fold"][split["component_id"] == component]).size == 1
