import numpy as np

from ptcr.hsc import HcatHierarchy
from ptcr.prefix_ltt_cache import certify_all_prefixes, prefix_loss_matrix


def test_prefix_loss_is_cumulative_and_candidate_specific() -> None:
    hierarchy = HcatHierarchy.from_classes(("3301010101", "3302000000"))
    labels = np.array([0, 1])
    root = 0
    wrong_leaf = int(hierarchy.leaf_indices[1])
    nodes = np.array(
        [
            [[root, wrong_leaf, wrong_leaf], [root, root, root]],
            [[root, root, root], [root, root, root]],
        ]
    )

    losses = prefix_loss_matrix(hierarchy, nodes, labels)

    np.testing.assert_allclose(losses[0, 0], [0.0, 0.5, 2 / 3])
    np.testing.assert_allclose(losses[1], 0.0)


def test_prefix_bonferroni_certifies_only_clear_candidate() -> None:
    losses = np.zeros((2, 2000, 3), dtype=np.float32)
    losses[0] = 0.09
    safe, cells, risk = certify_all_prefixes(losses, np.arange(2000))

    assert safe.tolist() == [False, True]
    assert cells[0].tolist() == [False, False, False]
    assert cells[1].tolist() == [True, True, True]
    np.testing.assert_allclose(risk[:, 0], [0.09, 0.0])
