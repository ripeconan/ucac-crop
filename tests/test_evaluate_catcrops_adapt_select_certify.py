from __future__ import annotations

import numpy as np

from ptcr.evaluate_catcrops_adapt_select_certify import (
    certify_frozen_choice,
    select_on_adaptation,
)


def test_adaptation_selection_uses_risk_constraint_then_utility() -> None:
    utility = np.asarray(
        [
            [0.1, 0.1, 0.0],
            [0.8, 0.8, 0.0],
            [0.9, 0.9, 0.0],
        ]
    )
    loss = np.asarray(
        [
            [0.00, 0.00, 0.0],
            [0.05, 0.05, 1.0],
            [0.20, 0.20, 0.0],
        ]
    )
    selected, _, risk = select_on_adaptation(
        utility, loss, np.asarray([0, 1]), risk_margin=0.08
    )

    assert selected == 1
    assert np.allclose(risk, [0.0, 0.05, 0.2])


def test_prefix_adaptation_requires_every_prefix_safe() -> None:
    utility = np.asarray([[0.2, 0.2], [0.9, 0.9]])
    loss = np.asarray(
        [
            [[0.01, 0.01], [0.01, 0.01]],
            [[0.01, 0.20], [0.01, 0.20]],
        ]
    )

    selected, _, _ = select_on_adaptation(
        utility, loss, np.asarray([0, 1]), risk_margin=0.08
    )

    assert selected == 0


def test_certification_pays_only_frozen_choice_and_prefixes() -> None:
    offline = np.zeros((99, 3500), dtype=np.float64)
    offline_result = certify_frozen_choice(offline, 73, np.arange(3500))
    prefix = np.zeros((99, 3500, 12), dtype=np.float64)
    prefix_result = certify_frozen_choice(prefix, 73, np.arange(3500))

    assert offline_result["certified"] is True
    assert offline_result["multiplicity"] == 1
    assert offline_result["threshold"] == 0.05
    assert prefix_result["certified"] is True
    assert prefix_result["multiplicity"] == 12
    assert np.isclose(prefix_result["threshold"], 0.05 / 12)


def test_certification_rejects_high_risk_choice_to_root() -> None:
    loss = np.ones((2, 3500), dtype=np.float64) * 0.11
    result = certify_frozen_choice(loss, 1, np.arange(3500))

    assert result["certified"] is False
    assert result["status"] == "REJECTED_ROOT_FALLBACK"
    assert result["p_values"] == 1.0
