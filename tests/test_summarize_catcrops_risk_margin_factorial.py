from ptcr.summarize_catcrops_risk_margin_factorial import (
    _factorial_contrasts,
    summarize_rows,
)


def _cell(aucst: float, branch: float) -> dict[str, float]:
    return {
        "aucst": aucst,
        "wrong": 0.07,
        "final_information": 0.95,
        "final_accuracy": 0.92,
        "wrong_branch_advantage": branch,
    }


def test_factorial_contrasts_and_primary_history_attribution() -> None:
    cells = {
        "current_risk080": _cell(0.80, 0.19),
        "current_risk078": _cell(0.80, 0.19),
        "two_year_risk080": _cell(0.82, 0.17),
        "two_year_risk078": _cell(0.825, 0.165),
    }
    contrasts = _factorial_contrasts(cells)
    assert abs(contrasts["history_effect_at_risk080"]["aucst"] - 0.02) < 1e-12
    assert abs(contrasts["history_x_margin_interaction"]["aucst"] - 0.005) < 1e-12
    result = summarize_rows(
        [
            {"contrasts": contrasts},
            {"contrasts": contrasts},
            {"contrasts": contrasts},
        ]
    )
    assert result["frozen_attribution"]["history_passes_at_risk080"]
    assert result["frozen_attribution"]["history_passes_at_risk078"]
    assert result["frozen_attribution"]["history_is_primary_effect"]
