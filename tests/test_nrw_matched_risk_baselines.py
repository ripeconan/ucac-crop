import numpy as np

from ptcr.nrw_matched_risk_baselines import select_family


def test_select_family_uses_control_only_when_it_improves_matched_hsc():
    hsc = [
        {"theta": .9, "aucst": .40, "mean_wrong": .01,
         "early_aucst": .2, "early_wrong": .01},
        {"theta": .8, "aucst": .50, "mean_wrong": .05,
         "early_aucst": .3, "early_wrong": .03},
    ]
    anchor = hsc[1]
    controls = [{
        "threshold": .7, "veto_rate": .1, "aucst_delta": -.05,
        "mean_wrong_delta": -.04, "early_aucst_delta": 0.,
        "early_wrong_delta": -.02,
    }]
    selected = select_family(hsc, anchor, controls, "control")
    assert selected["0.02"]["source"] == "control"
    assert np.isclose(selected["0.02"]["selection_aucst_delta"], .05)
    assert selected["0.06"]["source"] == "vanilla_hsc"
