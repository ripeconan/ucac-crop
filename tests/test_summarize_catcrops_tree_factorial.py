import copy

import pytest

from ptcr.summarize_catcrops_tree_factorial import RUNS, SEEDS, summarize


def _result(backbone: int, tree: int) -> dict:
    method = {"selected": "ROOT_fallback", "cal_certified_count": 0, "test_aucst": 0.0}
    prefix_method = {
        "selected": "ROOT_fallback",
        "all_prefix_certified_candidates": 0,
        "test_aucst": 0.0,
    }
    dense = {"test_aucst": 0.2}
    comparison = {"mean": -0.2, "ci95": [-0.21, -0.19]}
    return {
        "provenance": {
            "cal_parcel_ids_hash": "cal",
            "test_parcel_ids_hash": "test",
            "split_file_hash": "split",
            "checkpoint_hash": f"policy-{backbone}-{tree}",
            "model_seed": 0,
            "baseline_checkpoint_hash": f"backbone-{backbone}",
            "tree": {"fingerprint": f"tree-{tree}"},
        },
        "offline_mean_risk_ltt": {
            "policy": copy.deepcopy(method),
            "dense_hsc": copy.deepcopy(dense),
            "policy_minus_dense_hsc": copy.deepcopy(comparison),
        },
        "prefix_uniform_ltt": {
            "policy": copy.deepcopy(prefix_method),
            "dense_hsc": copy.deepcopy(dense),
            "policy_minus_dense_hsc": copy.deepcopy(comparison),
        },
    }


def test_factorial_diagonal_runs_fix_policy_seed_zero() -> None:
    assert RUNS[(7, 7)] == "cat_seed_factorial_b7_p0_20260728"
    assert RUNS[(42, 42)] == "cat_seed_factorial_b42_p0_20260728"


def test_factorial_audit_rejects_mixed_policy_seeds() -> None:
    results = {(backbone, tree): _result(backbone, tree) for backbone in SEEDS for tree in SEEDS}
    results[(7, 7)]["provenance"]["model_seed"] = 7
    with pytest.raises(ValueError, match="model_seed=0"):
        summarize(results)
