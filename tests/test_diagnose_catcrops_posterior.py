from __future__ import annotations

import numpy as np

from ptcr.diagnose_catcrops_posterior import fit_temperature, posterior_metrics


def test_posterior_metrics_perfect_predictions() -> None:
    scores = np.asarray(
        [
            [[8.0, -8.0], [7.0, -7.0]],
            [[-8.0, 8.0], [-7.0, 7.0]],
        ],
        dtype=np.float32,
    )
    result = posterior_metrics(scores, np.asarray([0, 1]))
    assert result["samples"] == 2
    assert result["parcel_cutoff_predictions"] == 4
    assert result["accuracy"] == 1.0
    assert result["nll"] < 1e-5
    assert len(result["per_cutoff"]) == 2


def test_temperature_fit_softens_overconfident_errors() -> None:
    scores = np.asarray(
        [
            [[8.0, -8.0]],
            [[8.0, -8.0]],
            [[8.0, -8.0]],
            [[8.0, -8.0]],
        ],
        dtype=np.float32,
    )
    labels = np.asarray([0, 0, 1, 1])
    raw = posterior_metrics(scores, labels)["nll"]
    temperature, fitted = fit_temperature(scores, labels)
    assert temperature > 1.0
    assert fitted < raw


def test_temperature_does_not_change_accuracy() -> None:
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(20, 3, 4)).astype(np.float32)
    labels = rng.integers(0, 4, size=20)
    raw = posterior_metrics(scores, labels, temperature=1.0)
    scaled = posterior_metrics(scores, labels, temperature=2.5)
    assert raw["accuracy"] == scaled["accuracy"]
