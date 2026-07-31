import numpy as np

from ptcr.actionability_probe import build_geometry
from ptcr.evaluate_nrw_b0 import build_official_hierarchy
from ptcr.nrw_hazard_veto import (
    route_hold,
    route_perfect_hold,
    route_perfect_three_action,
)


def _hierarchy():
    return build_official_hierarchy(
        ["CODE_1", "CODE_2", "CODE_3"],
        {"leaves": [
            {"code": 1, "group": "A"},
            {"code": 2, "group": "A"},
            {"code": 3, "group": "B"},
        ]},
    )


def test_label_free_hold_is_one_cutoff_and_irreversible():
    hierarchy = _hierarchy()
    geo = build_geometry(hierarchy)
    leaf0 = int(hierarchy.leaf_indices[0])
    independent = np.array([[1, leaf0, leaf0]])
    trajectory = route_hold(independent, np.array([[False, True, False]]), geo)
    assert trajectory[0, 0] == 1
    assert trajectory[0, 1] == 1
    assert trajectory[0, 2] == leaf0


def test_perfect_hold_never_leaves_true_path_and_can_reconsider():
    hierarchy = _hierarchy()
    geo = build_geometry(hierarchy)
    wrong = int(hierarchy.leaf_indices[1])
    correct = int(hierarchy.leaf_indices[0])
    independent = np.array([[wrong, correct, correct]])
    trajectory, veto = route_perfect_hold(independent, np.array([0]), geo)
    assert veto.tolist() == [[True, False, False]]
    assert np.all(geo["desc"][trajectory, 0])
    assert trajectory[0, 1] == correct


def test_three_action_uses_correct_current_candidate_instead_of_wrong_history():
    hierarchy = _hierarchy()
    geo = build_geometry(hierarchy)
    wrong = int(hierarchy.leaf_indices[1])
    correct = int(hierarchy.leaf_indices[0])
    trajectory, action = route_perfect_three_action(
        np.array([[wrong]]), np.array([[correct]]), np.array([0]), geo)
    assert trajectory[0, 0] == correct
    assert action[0, 0] == 2
