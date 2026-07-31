import numpy as np

from ptcr.confusion_tree import build_confusion_tree
from ptcr.hsc import HcatHierarchy
from ptcr.strong_baselines_cache import hsc_independent_grid
from ptcr.tseg import same_tree_hsc_climbing


def test_vectorized_hsc_grid_matches_reference() -> None:
    hierarchy = HcatHierarchy.from_classes(
        ("3301010101", "3301010102", "3302000000")
    )
    rng = np.random.default_rng(8)
    post = rng.dirichlet(np.ones(3), size=(11, 4)).reshape(11, 4, 3).astype(np.float32)
    grid = np.array([0.15, 0.5, 0.85])

    actual = hsc_independent_grid(hierarchy, post, grid)
    for threshold_index, threshold in enumerate(grid):
        for cutoff in range(post.shape[1]):
            expected = same_tree_hsc_climbing(
                hierarchy, post[:, cutoff], float(threshold)
            )
            np.testing.assert_array_equal(
                actual[threshold_index, :, cutoff], expected
            )


def test_vectorized_hsc_grid_supports_source_confusion_tree() -> None:
    rng = np.random.default_rng(23)
    labels = np.repeat(np.arange(3), 8)
    validation = rng.dirichlet(np.ones(3), size=(24, 4)).reshape(24, 4, 3)
    tree = build_confusion_tree(validation, labels)
    target = rng.dirichlet(np.ones(3), size=(9, 4)).reshape(9, 4, 3).astype(np.float32)
    grid = np.array([0.2, 0.7])

    actual = hsc_independent_grid(tree, target, grid)
    for threshold_index, threshold in enumerate(grid):
        for cutoff in range(target.shape[1]):
            expected = same_tree_hsc_climbing(
                tree, target[:, cutoff], float(threshold)
            )
            np.testing.assert_array_equal(
                actual[threshold_index, :, cutoff], expected
            )
