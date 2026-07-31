import numpy as np

from ptcr.tree_time_v3 import rollout_calibrated, select_calibrated


def test_v3_basic():
    rng = np.random.default_rng(0)
    n, t, c = 120, 6, 4
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    for i, y in enumerate(labels):
        for k in range(t):
            logits[i, k, y] += 0.25 * k + 0.4
    p = np.exp(logits)
    p /= p.sum(2, keepdims=True)
    fit = select_calibrated(p, labels, budgets=(0.2, 0.3))
    traj = rollout_calibrated(p, fit)
    assert traj.shape == (n, t)
    assert np.all(traj[:, -1] > 0)
