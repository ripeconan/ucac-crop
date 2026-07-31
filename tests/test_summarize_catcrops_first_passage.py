from __future__ import annotations

from copy import deepcopy

import pytest

from ptcr.summarize_catcrops_first_passage import summarize_pair


def _result(variant: str, aucst: float, wrong_advantage: float) -> dict:
    return {
        "variant": variant,
        "seed": 6,
        "heldout_source_evaluation": {
            "hsc": {"aucst": aucst, "wrong": 0.09},
            "leaf": {"final_accuracy": 0.80},
            "branch_margin": {
                "mean_true_minus_sibling_margin": 0.20,
                "any_prefix_wrong_branch_advantage_rate": wrong_advantage,
            },
        },
        "provenance": {
            "split_artifact_sha256": "split",
            "tree_artifact_sha256": "tree",
            "selection_indices_sha256": "select",
            "heldout_source_indices_sha256": "eval",
            "target_data_read": False,
        },
    }


def test_summarize_pair_passes_frozen_directional_gate() -> None:
    control = _result("multi_prefix_ce", 0.60, 0.30)
    tfpr = _result("tfpr", 0.62, 0.28)
    tfpr["heldout_source_evaluation"]["branch_margin"][
        "mean_true_minus_sibling_margin"
    ] = 0.23
    result = summarize_pair(control, tfpr)
    assert result["directional_gate"]["pass"]
    assert result["tfpr_minus_control"]["hsc_aucst"] == pytest.approx(0.02)


def test_summarize_pair_rejects_partition_mismatch() -> None:
    control = _result("multi_prefix_ce", 0.60, 0.30)
    tfpr = deepcopy(_result("tfpr", 0.62, 0.28))
    tfpr["provenance"]["heldout_source_indices_sha256"] = "different"
    with pytest.raises(ValueError, match="heldout_source_indices"):
        summarize_pair(control, tfpr)


def test_summarize_pair_accepts_pareto_variant() -> None:
    control = _result("multi_prefix_ce", 0.60, 0.30)
    tfpr = _result("tfpr_pareto", 0.62, 0.28)
    result = summarize_pair(control, tfpr)
    assert result["variant"] == "tfpr_pareto"
