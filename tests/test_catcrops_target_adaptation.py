import numpy as np

from ptcr.build_catcrops_target_adaptation import (
    fit_temperature_with_bias,
    transform_scores,
)
from ptcr.eval_occupancy_ltt import _fixed_random_partition, three_way_partition


def test_three_way_partition_is_disjoint_and_preserves_original_test() -> None:
    adapt, cert, test = three_way_partition(100, 10, 20, 4)
    original_cal, original_test = _fixed_random_partition(np.arange(100), 30, 4)
    assert not set(adapt) & set(cert)
    assert not set(adapt) & set(test)
    assert not set(cert) & set(test)
    np.testing.assert_array_equal(np.concatenate([adapt, cert]), original_cal)
    np.testing.assert_array_equal(test, original_test)


def test_temperature_with_bias_is_finite_and_transforms_probabilities() -> None:
    scores = np.asarray([[[3.0, 0.0]], [[0.0, 1.0]], [[1.0, 0.0]]], dtype=np.float32)
    labels = np.asarray([0, 1, 0])
    bias = np.asarray([-0.2, 0.2], dtype=np.float32)
    temperature, nll = fit_temperature_with_bias(scores, labels, bias)
    posterior = transform_scores(scores, temperature, bias)
    assert temperature > 0 and np.isfinite(nll)
    np.testing.assert_allclose(posterior.sum(axis=-1), 1.0, atol=1e-6)
