from __future__ import annotations

import numpy as np

from ptcr.confusion_tree import FlatLabelTree
from ptcr.run_paired_hazard_controller import _gate, _reference_frontier


def tiny_hierarchy() -> FlatLabelTree:
    descendants = np.asarray(
        [
            [True, True],
            [True, False],
            [False, True],
        ],
        dtype=bool,
    )
    return FlatLabelTree(
        n_classes=2,
        n_nodes=3,
        parent=np.asarray([-1, 0, 0], dtype=np.int64),
        children=((1, 2), (), ()),
        descendants=descendants,
        information_coverage=np.asarray([0.0, 1.0, 1.0], dtype=np.float64),
        leaf_indices=np.asarray([1, 2], dtype=np.int64),
    )


def test_reference_frontier_includes_extended_thresholds() -> None:
    posterior = np.asarray(
        [
            [[0.9995, 0.0005]] * 12,
            [[0.0005, 0.9995]] * 12,
        ],
        dtype=np.float32,
    )
    labels = np.asarray([0, 1], dtype=np.int64)
    hierarchy = tiny_hierarchy()
    # Minimal geometry matching the flat two-leaf tree.
    from ptcr.actionability_probe import build_geometry

    result = _reference_frontier(
        posterior, labels, hierarchy, build_geometry(hierarchy), risk_limit=0.0
    )
    assert result["chosen"]["mean_wrong"] == 0.0
    assert max(row["theta"] for row in result["frontier"]) > 0.999


def test_gate_requires_nonzero_safe_material_gain() -> None:
    row = {
        "0.06": {
            "target_aucst_delta": 0.006,
            "target_wrong_delta": 0.001,
            "target_aucst_block_bootstrap": {"ci95_low": 0.002},
            "target_strata": {"previous_same": {"aucst_delta": -0.001}},
            "source": "source_refit_dual_epistemic_hazard_veto",
        }
    }
    assert _gate(row)["pass"]
    row["0.06"]["source"] = "vanilla_hsc"
    assert not _gate(row)["pass"]
