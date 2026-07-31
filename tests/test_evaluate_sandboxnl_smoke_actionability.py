from __future__ import annotations

import numpy as np

from ptcr.evaluate_nrw_b0 import _block_bootstrap, block_folds
from ptcr.evaluate_sandboxnl_smoke_actionability import (
    aggregate_verdict,
    build_hcat_smoke_hierarchy,
    hcat_prefix_length,
    is_hcat_ancestor,
)


def test_hcat_smoke_hierarchy_groups_official_prefixes() -> None:
    codes = ["3310101001", "3310101002", "3330000000"]
    catalog = [
        "3310000000",
        "3310100000",
        "3310101000",
        "3310101001",
        "3310101002",
        "3330000000",
    ]
    tree = build_hcat_smoke_hierarchy(codes, catalog)
    assert tree.n_classes == 3
    assert tree.n_nodes == 10
    assert hcat_prefix_length("3310101000") == 7
    assert is_hcat_ancestor("3310101000", codes[0])
    assert not is_hcat_ancestor("3310101001", codes[1])
    assert tree.descendants[0].tolist() == [True, True, True]


def test_aggregate_verdict_requires_all_three_frozen_seeds() -> None:
    row = {
        "gate": {"pass_G1_G2_G3_G5": True},
        "lambda": {"history_independent_value": True},
        "oracle_deltas": {"aucst_delta": 0.02},
        "probe_deltas": {"aucst_delta": 0.01},
        "release_threshold": 0.5,
    }
    result = aggregate_verdict({0: row, 7: row, 42: row})
    assert result["screen_status"] == "PASS"
    failed = {**row, "release_threshold": 0.0}
    result = aggregate_verdict({0: row, 7: failed, 42: row})
    assert result["screen_status"] == "FAIL"
    assert result["nonzero_safe_release_3_of_3"] is False


def test_generic_block_protocol_keeps_folds_balanced() -> None:
    blocks = np.asarray([f"b{index:02d}" for index in range(17) for _ in range(2)])
    folds, mapping = block_folds(blocks, expected_blocks=None)
    assert len(folds) == len(blocks)
    counts = np.bincount(list(mapping.values()), minlength=5)
    assert counts.max() - counts.min() <= 1
    result = _block_bootstrap(np.ones(len(blocks)), blocks, expected_blocks=None)
    assert result["n_blocks"] == 17
    assert result["parcel_mean"] == 1.0
