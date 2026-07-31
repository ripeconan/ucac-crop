from ptcr.summarize_catcrops_risk_margin_confirm import summarize_rows


def test_frozen_risk_margin_criteria_require_all_four_metrics() -> None:
    rows = [
        {
            "delta": {
                "aucst": 0.012,
                "wrong": 0.001,
                "final_information": 0.004,
                "final_accuracy": 0.002,
                "wrong_branch_advantage": -0.012,
            }
        },
        {
            "delta": {
                "aucst": 0.010,
                "wrong": 0.002,
                "final_information": 0.002,
                "final_accuracy": 0.001,
                "wrong_branch_advantage": -0.010,
            }
        },
        {
            "delta": {
                "aucst": 0.011,
                "wrong": 0.0015,
                "final_information": 0.003,
                "final_accuracy": 0.0015,
                "wrong_branch_advantage": -0.011,
            }
        },
    ]
    result = summarize_rows(rows)
    assert result["confirmatory_pass"] is True
    rows[0]["delta"]["wrong"] = 0.02
    assert summarize_rows(rows)["confirmatory_pass"] is False
