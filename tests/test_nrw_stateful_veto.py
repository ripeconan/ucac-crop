import numpy as np

from ptcr.actionability_probe import build_geometry
from ptcr.evaluate_nrw_b0 import build_official_hierarchy
from ptcr.nrw_stateful_veto import select_matched_risk_family, teacher_forced_examples


def test_teacher_forcing_labels_complete_hazard_episode_and_stays_safe():
    hierarchy = build_official_hierarchy(
        ["CODE_1", "CODE_2", "CODE_3"],
        {"leaves": [{"code": 1, "group": "A"}, {"code": 2, "group": "A"},
                    {"code": 3, "group": "B"}]})
    geo = build_geometry(hierarchy)
    wrong = int(hierarchy.leaf_indices[1]); correct = int(hierarchy.leaf_indices[0])
    h_indep = np.array([[wrong, wrong, correct]])
    c_indep = np.array([[correct, correct, correct]])
    posterior = np.full((1, 3, 3), 1 / 3, dtype=np.float32)
    base = np.zeros((1, 3, 16), dtype=np.float32)
    features, targets = teacher_forced_examples(
        base, posterior, posterior, h_indep, c_indep, np.array([0]), geo)
    assert features.shape == (1, 3, 26)
    assert targets.tolist() == [[True, True, False]]


def test_matched_risk_union_chooses_veto_only_when_it_beats_hsc():
    hsc = [
        {"theta": 0.9, "aucst": 0.40, "mean_wrong": 0.02,
         "early_aucst": 0.3, "early_wrong": 0.01},
        {"theta": 0.8, "aucst": 0.50, "mean_wrong": 0.08,
         "early_aucst": 0.4, "early_wrong": 0.04},
    ]
    anchor = hsc[1]
    veto = [
        {"threshold": 0.9, "veto_rate": 0.1, "aucst_delta": -0.05,
         "mean_wrong_delta": -0.06, "early_aucst_delta": -0.02,
         "early_wrong_delta": -0.03},
        {"threshold": 1.0, "veto_rate": 0.0, "aucst_delta": 0.0,
         "mean_wrong_delta": 0.0, "early_aucst_delta": 0.0,
         "early_wrong_delta": 0.0},
    ]
    choices = select_matched_risk_family(hsc, anchor, veto)
    assert choices["0.02"]["source"] == "stateful_veto"
    assert choices["0.08"]["source"] == "vanilla_hsc"
