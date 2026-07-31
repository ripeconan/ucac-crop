import numpy as np

from ptcr.paired_bootstrap_catcrops_positive import _bootstrap_delta


def test_paired_bootstrap_preserves_exact_constant_delta() -> None:
    reference = {
        "aucst": np.linspace(0.1, 0.8, 20),
        "wrong": np.linspace(0.0, 0.2, 20),
    }
    candidate = {
        "aucst": reference["aucst"] + 0.03,
        "wrong": reference["wrong"] - 0.01,
    }
    result = _bootstrap_delta(
        candidate,
        reference,
        np.arange(20),
        replicates=200,
        seed=7,
    )
    assert abs(result["aucst"]["delta"] - 0.03) < 1e-12
    assert abs(result["aucst"]["ci95_low"] - 0.03) < 1e-12
    assert result["wrong"]["probability_delta_lt_zero"] == 1.0
