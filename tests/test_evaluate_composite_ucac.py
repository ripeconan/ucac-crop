import numpy as np

from ptcr.evaluate_composite_ucac_nrw import _geometry_qualified


def test_geometry_qualified_pads_noncore_parcels_with_zero_difference():
    reference = {
        "aucst": np.asarray([0.2, 0.4, 0.6]),
        "mean_wrong": np.asarray([0.1, 0.2, 0.3]),
    }
    method = {
        "aucst": np.asarray([0.3, 0.5, 0.5]),
        "mean_wrong": np.asarray([0.0, 0.2, 0.2]),
    }
    # Core has three rows, while the full population has two additional rows.
    core_blocks = np.asarray(["a", "a", "b"])
    full_blocks = np.asarray(["a", "a", "a", "b", "b"])
    result = _geometry_qualified(method, reference, core_blocks, full_blocks)

    assert result["n_core"] == 3
    assert result["n_full"] == 5
    assert np.isclose(result["aucst_delta"], (0.1 + 0.1 - 0.1) / 5)
    assert np.isclose(result["mean_wrong_delta"], (-0.1 + 0.0 - 0.1) / 5)
    assert np.isclose(
        result["block_differences"]["a"]["aucst_delta_with_zero_fallback"],
        0.2 / 3,
    )
    assert np.isclose(
        result["block_differences"]["b"]["aucst_delta_with_zero_fallback"],
        -0.1 / 2,
    )
