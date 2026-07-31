import numpy as np

from ptcr.nrw_epistemic_hazard_veto import epistemic_features


def test_epistemic_features_zero_for_identical_members_and_positive_on_disagreement():
    member = np.array([[[[.8, .2], [.6, .4]]]], dtype=np.float64)
    identical = np.repeat(member, 3, axis=0)
    features = epistemic_features(identical, identical, np.array([0]))
    assert np.allclose(features, 0.0, atol=1e-7)
    disagree = identical.copy()
    disagree[1, 0, 0] = [.2, .8]
    features = epistemic_features(disagree, disagree, np.array([0]))
    assert features[0, 0, 0] > 0
    assert features[0, 0, 2] > 0
