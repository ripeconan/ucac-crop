import numpy as np

from ptcr.ensemble_nrw_logits import _softmax


def test_probability_ensemble_can_be_represented_as_logits():
    a = np.array([[[2.0, 0.0]]])
    b = np.array([[[0.0, 2.0]]])
    mean = (_softmax(a) + _softmax(b)) / 2
    recovered = _softmax(np.log(mean))
    assert np.allclose(recovered, mean)
