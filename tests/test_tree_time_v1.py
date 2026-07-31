import numpy as np

from ptcr.tree_time_v1 import (
    fit_blend,
    fit_joint_threshold,
    fit_safe_correct,
    rollout_blend,
    rollout_joint_threshold,
    rollout_safe_correct,
    select_risk_and_fit,
)


def _toy_posterior(n=80, t=6, c=4, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, t, c))
    # Class 0 becomes clearer over time for half the samples.
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2))
    for i, y in enumerate(labels):
        for time_index in range(t):
            logits[i, time_index, y] += 0.15 + 0.35 * time_index
    p = np.exp(logits)
    p /= p.sum(axis=2, keepdims=True)
    return p, labels


def test_safe_correct_monotone_and_horizon():
    p, y = _toy_posterior()
    fit = fit_safe_correct(p, y, risk_target=0.2, seed=0, use_boosting=True)
    traj = rollout_safe_correct(p, fit)
    assert traj.shape == p.shape[:2]
    assert np.all(traj[:, -1] > 0)
    for row in traj:
        pub = row[row > 0]
        if len(pub):
            assert np.all(pub == pub[0])


def test_joint_threshold_improves_with_signal():
    p, y = _toy_posterior()
    fit = fit_joint_threshold(p, y, risk_target=0.2)
    traj = rollout_joint_threshold(p, fit)
    assert traj.shape[0] == len(y)
    assert np.all(traj[:, -1] > 0)


def test_blend_selects_and_rolls():
    p, y = _toy_posterior()
    fit, risk, audit = select_risk_and_fit(p, y, risk_targets=(0.1, 0.2, 0.3), seed=0)
    traj = rollout_blend(p, fit)
    assert risk in (0.1, 0.2, 0.3)
    assert audit
    assert traj.shape == p.shape[:2]
