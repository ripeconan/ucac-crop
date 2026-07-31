from ptcr.summarize_catcrops_source_tree_selection import best_feasible


def test_best_feasible_selects_highest_aucst_under_risk_limit():
    records = [
        {
            "epoch": 1,
            "val_hard": [
                {"bias": 0.0, "aucst": 0.9, "mean_wrong": 0.2},
                {"bias": 1.0, "aucst": 0.6, "mean_wrong": 0.09},
            ],
        },
        {
            "epoch": 2,
            "val_hard": [
                {"bias": 2.0, "aucst": 0.7, "mean_wrong": 0.10},
            ],
        },
    ]
    assert best_feasible(records) == {
        "epoch": 2,
        "bias": 2.0,
        "aucst": 0.7,
        "risk": 0.10,
    }
