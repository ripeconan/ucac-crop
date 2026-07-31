from __future__ import annotations

import numpy as np

from ptcr.train_sandboxnl_smoke import (
    choose_internal_validation_blocks,
    prefix_metrics,
    transform_features,
)


def test_transform_features_preserves_presence_and_logs_positive_values() -> None:
    source = np.asarray([[[[1.0, 2.0, 1.0]]]], dtype=np.float32)
    transformed, continuous = transform_features(source, ["vv_mean_r015", "n_acq_r015", "present_r015"])
    assert continuous == [0, 1]
    assert transformed[0, 0, 0, 0] == np.float32(np.log1p(1.0))
    assert transformed[0, 0, 0, 1] == 2.0
    assert transformed[0, 0, 0, 2] == 1.0


def test_prefix_metrics_uses_each_causal_cutoff() -> None:
    posterior = np.asarray(
        [
            [[0.4, 0.6], [0.8, 0.2]],
            [[0.7, 0.3], [0.2, 0.8]],
        ]
    )
    result = prefix_metrics(posterior, np.asarray([0, 1]))
    assert result["rows"][0]["accuracy"] == 0.0
    assert result["rows"][1]["accuracy"] == 1.0
    assert result["mean_monthly"]["accuracy"] == 0.5


def test_internal_validation_is_block_disjoint() -> None:
    blocks = np.asarray([f"b{index:02d}" for index in range(20)])
    roles = np.asarray(["train"] * 15 + ["selection"] * 3 + ["evaluation"] * 2)
    chosen = choose_internal_validation_blocks(blocks, roles)
    assert chosen
    assert chosen.issubset(set(blocks[roles == "train"]))
    assert chosen.isdisjoint(set(blocks[roles != "train"]))
