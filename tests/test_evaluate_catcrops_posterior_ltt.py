from __future__ import annotations

import pytest

from ptcr.evaluate_catcrops_posterior_ltt import certification_risk_cutoff


def test_certification_risk_cutoff_matches_frozen_protocol() -> None:
    cutoff = certification_risk_cutoff(99, 5000)
    assert cutoff == pytest.approx(0.0724485, abs=1e-6)
    assert certification_risk_cutoff(99, 2500) < cutoff


def test_certification_risk_cutoff_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError):
        certification_risk_cutoff(0, 5000)
