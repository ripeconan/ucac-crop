from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ptcr.train_occupancy_policy import _load_common_tree_posterior


def _write_cache(path: Path, logits: np.ndarray, labels: np.ndarray) -> None:
    path.mkdir()
    (path / "metadata.json").write_text(json.dumps({"classes": [10, 20]}), encoding="utf-8")
    np.save(path / "validation_indices.npy", np.asarray([3, 5]))
    np.save(path / "validation_labels.npy", labels)
    np.save(path / "validation_logits.npy", logits)


def test_common_tree_posterior_uses_mean_logits(tmp_path: Path) -> None:
    labels = np.asarray([0, 1])
    left = np.asarray([[[2.0, 0.0]], [[0.0, 2.0]]], dtype=np.float32)
    right = np.asarray([[[0.0, 2.0]], [[2.0, 0.0]]], dtype=np.float32)
    _write_cache(tmp_path / "left", left, labels)
    _write_cache(tmp_path / "right", right, labels)
    protocol = SimpleNamespace(classes=(10, 20), validation_indices=np.asarray([3, 5]))
    posterior, observed_labels = _load_common_tree_posterior(
        [tmp_path / "left", tmp_path / "right"], protocol
    )
    np.testing.assert_allclose(posterior, 0.5)
    np.testing.assert_array_equal(observed_labels, labels)


def test_common_tree_posterior_rejects_misaligned_labels(tmp_path: Path) -> None:
    logits = np.zeros((2, 1, 2), dtype=np.float32)
    _write_cache(tmp_path / "left", logits, np.asarray([0, 1]))
    _write_cache(tmp_path / "right", logits, np.asarray([1, 0]))
    protocol = SimpleNamespace(classes=(10, 20), validation_indices=np.asarray([3, 5]))
    with pytest.raises(ValueError, match="labels differ"):
        _load_common_tree_posterior([tmp_path / "left", tmp_path / "right"], protocol)
