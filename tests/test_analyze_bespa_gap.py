"""Checks for the frozen BESPA oracle-gap decomposition."""

from __future__ import annotations

import numpy as np

from ptcr.analyze_bespa_gap import shapley_shortfall


def test_shapley_shortfall_closes_and_is_symmetric() -> None:
    v00 = np.asarray([1.0, 2.0])
    v10 = np.asarray([3.0, 4.0])
    v01 = np.asarray([4.0, 5.0])
    v11 = np.asarray([7.0, 8.0])
    risk, value = shapley_shortfall(v00, v10, v01, v11)
    assert np.allclose(risk + value, v11 - v00)
    assert np.allclose(risk, np.asarray([2.5, 2.5]))
    assert np.allclose(value, np.asarray([3.5, 3.5]))


def test_shapley_shortfall_rejects_shape_drift() -> None:
    try:
        shapley_shortfall(
            np.zeros(2), np.zeros(2), np.zeros(3), np.zeros(2),
        )
    except ValueError:
        return
    raise AssertionError("shape drift was not rejected")
