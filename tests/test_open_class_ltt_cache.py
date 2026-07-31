import numpy as np

from ptcr.open_class_ltt_cache import _group_metrics


def test_group_metrics_reports_selected_candidate_and_empty_group() -> None:
    wrong = np.array([[0.0, 0.2, 0.4], [0.1, 0.3, 0.5]])
    aucst = np.array([[0.4, 0.5, 0.6], [0.6, 0.7, 0.8]])

    selected = _group_metrics(wrong, aucst, 1, np.array([0, 2]))
    empty = _group_metrics(wrong, aucst, 1, np.array([], dtype=int))

    assert selected == {"n": 2, "wrong": 0.3, "aucst": 0.7}
    assert empty == {"n": 0, "wrong": None, "aucst": None}


def test_group_metrics_root_fallback_has_zero_risk_and_utility() -> None:
    result = _group_metrics(
        np.ones((1, 2)), np.ones((1, 2)), None, np.array([0, 1])
    )
    assert result == {"n": 2, "wrong": 0.0, "aucst": 0.0}
