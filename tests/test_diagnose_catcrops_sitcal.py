from __future__ import annotations

import numpy as np
import pytest

from ptcr.diagnose_catcrops_sitcal import decompose_selected_delta


def test_selected_delta_decomposition_closes() -> None:
    baseline = np.array([0.1, 0.3, 0.2])
    transformed = np.array([0.2, 0.25, 0.4])
    result = decompose_selected_delta(baseline, transformed, 1, 2)
    assert result["total_delta"] == pytest.approx(0.1)
    assert result["posterior_effect_at_baseline_threshold"] == pytest.approx(-0.05)
    assert result["selection_effect_with_transformed_posterior"] == pytest.approx(0.15)


def test_selected_delta_requires_aligned_vectors() -> None:
    with pytest.raises(ValueError, match="aligned vectors"):
        decompose_selected_delta(np.zeros(2), np.zeros((2, 1)), 0, 0)
