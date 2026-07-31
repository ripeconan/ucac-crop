"""Checks for BESPA utility--risk frontier helpers."""

import numpy as np

from ptcr.audit_bespa_tradeoff import pareto_mask


def test_pareto_mask_maximises_utility_and_minimises_risk() -> None:
    utility = np.asarray([0.0, 1.0, 2.0, 1.5])
    risk = np.asarray([0.0, 1.0, 2.0, 0.5])
    assert pareto_mask(utility, risk).tolist() == [True, False, True, True]
