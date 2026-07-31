from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ptcr.probe_catcrops_cair import ancestor_examples, binary_auc, summarize


def test_binary_auc_handles_ties() -> None:
    labels = np.array([0, 1, 0, 1])
    assert binary_auc(labels, np.array([0.0, 1.0, 0.5, 1.0])) == pytest.approx(1.0)
    assert binary_auc(labels, np.ones(4)) == pytest.approx(0.5)


def test_probe_gate() -> None:
    rows = [
        {"delta_auc": 0.03, "delta_brier": -0.01} for _ in range(6)
    ] + [
        {"delta_auc": 0.0, "delta_brier": 0.001} for _ in range(2)
    ]
    result = summarize(rows)
    assert result["gate_passed"] is True
    rows[0]["delta_auc"] = -0.02
    assert summarize(rows)["gate_passed"] is False


def test_ancestor_examples_are_causal_and_exclude_root() -> None:
    hierarchy = SimpleNamespace(
        leaf_indices=np.array([1, 2]),
        parent=np.array([-1, 0, 0]),
        descendants=np.array([[1, 1], [1, 0], [0, 1]], dtype=bool),
        information_coverage=np.array([0.0, 1.0, 1.0]),
    )
    posterior = np.array(
        [
            [[0.8, 0.2], [0.6, 0.4]],
            [[0.3, 0.7], [0.4, 0.6]],
        ],
        dtype=np.float32,
    )
    features, wrong, baseline = ancestor_examples(
        hierarchy, posterior, np.array([0, 0])
    )
    assert features.shape == (4, 12)
    assert wrong.tolist() == [0.0, 0.0, 1.0, 1.0]
    assert baseline.tolist() == pytest.approx([0.2, 0.4, 0.3, 0.4])
