import numpy as np

from ptcr.nrw_risk_anchored_hazard_veto import route_shadow_hold, select_risk_anchored_choice


def test_risk_anchored_choice_never_changes_baseline_theta() -> None:
    hsc = [
        {"theta": .8, "aucst": .5, "mean_wrong": .05, "early_aucst": .4, "early_wrong": .04},
        {"theta": .9, "aucst": .4, "mean_wrong": .01, "early_aucst": .3, "early_wrong": .01},
    ]
    veto = [
        {"threshold": .7, "veto_rate": .1, "aucst_delta": .02,
         "mean_wrong_delta": -.01, "early_aucst_delta": .01, "early_wrong_delta": -.01},
    ]
    choice = select_risk_anchored_choice(hsc, veto, .06)
    assert choice["baseline_theta"] == choice["anchor_theta"] == .8
    assert choice["selection_wrong_delta"] <= 0
    assert choice["source"] == "risk_anchored_hazard"


def test_shadow_hold_cannot_accept_off_baseline_branch() -> None:
    # Nodes: root=0, A=1, B=2; leaves/classes are represented by desc columns.
    geo = {
        "desc": np.asarray([[1, 1], [1, 0], [0, 1]], dtype=bool),
        "anc": np.asarray([[1, 1, 1], [0, 1, 0], [0, 0, 1]], dtype=bool),
        "depth": np.asarray([0, 1, 1]),
    }
    independent = np.asarray([[1, 2]])
    # Baseline publishes A and rejects conflicting B.  A state-conditioned hold
    # could accept B from root later; shadow hold is constrained to baseline A.
    trajectory = route_shadow_hold(independent, np.asarray([[True, False]]), geo)
    assert trajectory.tolist() == [[0, 1]]


def test_shadow_hold_wrong_is_pointwise_subset_of_baseline_wrong() -> None:
    geo = {
        "desc": np.asarray([[1, 1], [1, 0], [0, 1]], dtype=bool),
        "anc": np.asarray([[1, 1, 1], [0, 1, 0], [0, 0, 1]], dtype=bool),
        "depth": np.asarray([0, 1, 1]),
    }
    rng = np.random.default_rng(17)
    independent = rng.integers(0, 3, size=(100, 12))
    hold = rng.random((100, 12)) < .3
    labels = rng.integers(0, 2, size=100)
    from ptcr.actionability_probe import _monotone_project
    baseline = _monotone_project(independent, geo)
    method = route_shadow_hold(independent, hold, geo)
    baseline_wrong = ~geo["desc"][baseline, labels[:, None]]
    method_wrong = ~geo["desc"][method, labels[:, None]]
    assert np.all(~method_wrong | baseline_wrong)
