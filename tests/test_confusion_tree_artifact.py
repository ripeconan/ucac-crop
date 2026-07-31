from pathlib import Path

import numpy as np

from ptcr.confusion_tree import (
    build_confusion_tree,
    load_tree_artifact,
    save_tree_artifact,
    tree_fingerprint,
)


def test_tree_artifact_roundtrip(tmp_path: Path) -> None:
    posterior = np.asarray(
        [
            [[0.8, 0.1, 0.1], [0.9, 0.05, 0.05]],
            [[0.1, 0.8, 0.1], [0.05, 0.9, 0.05]],
            [[0.1, 0.1, 0.8], [0.05, 0.05, 0.9]],
        ]
    )
    tree = build_confusion_tree(posterior, np.asarray([0, 1, 2]))
    metadata = {"tree_fingerprint": tree_fingerprint(tree), "variant": "test"}
    path = tmp_path / "tree.npz"
    save_tree_artifact(path, tree, metadata)
    observed, observed_metadata = load_tree_artifact(path)
    np.testing.assert_array_equal(observed.parent, tree.parent)
    np.testing.assert_array_equal(observed.descendants, tree.descendants)
    assert observed_metadata == metadata
