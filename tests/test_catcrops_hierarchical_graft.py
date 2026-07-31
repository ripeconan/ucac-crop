import numpy as np

from ptcr.confusion_tree import build_confusion_tree
from ptcr.evaluate_catcrops_hierarchical_graft import hierarchical_path_graft


def test_hierarchical_path_graft_is_normalized_and_respects_gate_extremes() -> None:
    rng = np.random.default_rng(9)
    logits = rng.normal(size=(40, 3, 3))
    posterior = np.exp(logits - logits.max(axis=-1, keepdims=True))
    posterior /= posterior.sum(axis=-1, keepdims=True)
    hierarchy = build_confusion_tree(posterior, np.repeat(np.arange(3), [14, 13, 13]))
    stable = rng.dirichlet(np.ones(3), size=(5, 4))
    dynamic = rng.dirichlet(np.ones(3), size=(5, 4))
    previous = np.array([1, 2, 3, 1, 0])

    no_revision = hierarchical_path_graft(
        hierarchy, stable, dynamic, np.zeros((5, 4)), previous, hard=False
    )
    full_revision = hierarchical_path_graft(
        hierarchy, stable, dynamic, np.ones((5, 4)), previous, hard=False
    )
    np.testing.assert_allclose(no_revision.sum(axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(full_revision.sum(axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(full_revision[:4], dynamic[:4], atol=1e-6)
    np.testing.assert_allclose(no_revision[4], stable[4], atol=1e-6)
