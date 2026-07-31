from ptcr.summarize_catcrops_positive_target_confirmed import summarize_deltas


def test_target_summary_distinguishes_strict_pass_from_partial_direction() -> None:
    rows = []
    for _ in range(3):
        rows.append(
            {
                "delta": {
                    "aucst": 0.005,
                    "wrong": 0.01,
                    "final_information": 0.02,
                    "final_leaf_accuracy": 0.01,
                    "wrong_branch_advantage_rate": -0.03,
                }
            }
        )
    result = summarize_deltas(rows)
    assert not result["strict_target_pass"]
    assert result["core_directions_hold_on_mean"]
    assert result["target_status"] == "PARTIAL_CORE_DIRECTION_BUT_RISK_UTILITY_GATES_FAIL"
