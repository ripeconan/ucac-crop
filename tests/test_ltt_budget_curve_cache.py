import numpy as np

from ptcr.ltt_budget_curve_cache import _evaluate_method_budget


def test_budget_evaluation_uses_nested_fixed_partition_and_reports_selection() -> None:
    n = 1_000
    population = np.arange(n)
    loss = np.stack([np.zeros(n), np.full(n, 0.5)])
    utility = np.stack([np.full(n, 0.4), np.full(n, 0.9)])
    grid = np.array([1.0, 2.0])

    result = _evaluate_method_budget(
        loss,
        utility,
        grid,
        population,
        n_cal=500,
        split_seed=0,
        risk_bound="iid_hoeffding",
    )

    assert result["n_test"] == 500
    assert result["selected_value"] == 1.0
    assert result["root_fallback"] is False
    assert result["test_risk"] == 0.0
    assert result["test_aucst"] == 0.4
