import numpy as np

from ptcr.tree_time_v2 import fit_v2, rollout_v2, select_v2


def _data():
    rng = np.random.default_rng(1)
    n, t, c = 100, 6, 5
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    for i, y in enumerate(labels):
        for k in range(t):
            logits[i, k, y] += 0.2 * k + 0.3
    p = np.exp(logits)
    p /= p.sum(2, keepdims=True)
    return p, labels


def test_v2_rollout_monotone():
    p, y = _data()
    fit, risk = select_v2(p, y, risk_targets=(0.15, 0.25), seed=0)
    traj = rollout_v2(p, fit)
    assert traj.shape == p.shape[:2]
    assert np.all(traj[:, -1] > 0)
    assert risk in (0.15, 0.25)
    for row in traj:
        pub = row[row > 0]
        if len(pub):
            assert np.all(pub == pub[0])
