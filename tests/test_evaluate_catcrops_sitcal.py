from __future__ import annotations

from ptcr.evaluate_catcrops_sitcal import summarize_sitcal


def _row(seed: int, offline: tuple[float, float, float], prefix: tuple[float, float, float]):
    return {
        "backbone_seed": seed,
        "methods": {
            "sitcal": {
                "offline": {"deployed": 0.9},
                "prefix": {"deployed": 0.9},
            }
        },
        "comparisons": {
            "offline_sitcal_minus_uncalibrated": {
                "mean": offline[0], "ci95": [offline[1], offline[2]]
            },
            "prefix_sitcal_minus_uncalibrated": {
                "mean": prefix[0], "ci95": [prefix[1], prefix[2]]
            },
        },
    }


def test_development_summary_applies_frozen_gate() -> None:
    rows = [_row(seed, (0.02, 0.01, 0.03), (0.02, 0.01, 0.03)) for seed in range(8)]

    summary = summarize_sitcal(rows, "development")

    assert summary["gate_passed"] is True
    assert summary["offline"]["positive_ci_seeds"] == 8


def test_development_summary_rejects_one_negative_seed() -> None:
    rows = [_row(seed, (0.02, 0.01, 0.03), (0.02, 0.01, 0.03)) for seed in range(8)]
    rows[3] = _row(3, (-0.02, -0.03, -0.01), (0.02, 0.01, 0.03))

    summary = summarize_sitcal(rows, "development")

    assert summary["gate_passed"] is False
    assert summary["offline"]["negative_ci_seeds"] == 1
