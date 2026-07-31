import numpy as np

from ptcr.pack_catcrops_spatial_history import neighborhood_previous_crop_features


def test_neighborhood_previous_crop_features_exclude_self_and_normalize() -> None:
    centers = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
    previous = np.array([0, 1, 1, -1])
    histogram, coverage, distance = neighborhood_previous_crop_features(
        centers, previous, num_classes=2, neighbors=2
    )
    np.testing.assert_allclose(histogram[:3].sum(axis=1), 1.0, atol=1e-6)
    assert histogram[0, 1] == 1.0
    assert coverage[3] == 1.0
    assert np.all(distance > 0)
