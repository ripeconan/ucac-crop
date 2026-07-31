import numpy as np

from ptcr.confusion_tree import build_confusion_tree
from ptcr.tseg import (
    fit_tseg,
    fit_tseg_with_diagnostics,
    monotone_project_tree,
    per_sample_aucst_hierarchical,
    rollout_tseg,
    _children_table,
    _depths,
    _node_probs,
    _sibling_lr_reference,
)


def _softmax(logits):
    p = np.exp(logits - logits.max(axis=2, keepdims=True))
    return p / p.sum(axis=2, keepdims=True)


def _reference_rollout(tree, posterior, fit):
    """Naive per-sample hold/descend rollout, independent of the vectorised one.

    Settles to a fixed point within each cutoff (matches the vectorised
    rollout): a sample descends as many levels as independently clear their
    per-(depth, time) gate at that cutoff.
    """

    values = np.asarray(posterior, dtype=np.float64)
    n_samples, n_times, _ = values.shape
    children = _children_table(tree)
    depths = _depths(tree)
    traj = np.zeros((n_samples, n_times), dtype=np.int32)
    held = np.zeros(n_samples, dtype=np.int32)
    for t in range(n_times):
        mass = _node_probs(tree, values[:, t])
        horizon = t == n_times - 1
        for i in range(n_samples):
            cur = int(held[i])
            while children[cur]:
                lr, best_c, best_m = _sibling_lr_reference(mass[i], children[cur])
                if best_c < 0:
                    break
                d = int(depths[cur])
                tau = fit.lr_thresholds[d, t]
                floor = fit.mass_floors[d, t]
                if horizon:
                    gate = (best_m >= max(0.5 * floor, 0.5)) or len(children[cur]) == 1
                else:
                    gate = np.isfinite(tau) and lr >= tau and best_m >= floor
                if gate:
                    cur = best_c
                else:
                    break
            held[i] = cur
            traj[i, t] = cur
    return traj


def test_confusion_tree_and_tseg_smoke():
    rng = np.random.default_rng(0)
    n, t, c = 80, 6, 5
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    for i, y in enumerate(labels):
        for k in range(t):
            logits[i, k, y] += 0.3 * k
    p = _softmax(logits)
    tree = build_confusion_tree(p, labels, early_fraction=0.5)
    assert tree.n_classes == c
    assert tree.descendants[0].all()
    fit = fit_tseg(tree, p, labels, risk_target=0.2)
    traj = rollout_tseg(tree, p, fit)
    assert traj.shape == (n, t)
    depths = tree.depths
    for i in range(n):
        for a, b in zip(traj[i, :-1], traj[i, 1:]):
            assert depths[b] >= depths[a] or b == a


def test_vectorised_rollout_matches_reference():
    rng = np.random.default_rng(7)
    n, t, c = 200, 8, 7
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    for i, y in enumerate(labels):
        for k in range(t):
            logits[i, k, y] += 0.45 * k
    p = _softmax(logits)
    tree = build_confusion_tree(p, labels, early_fraction=0.5)
    fit = fit_tseg(tree, p, labels, risk_target=0.15)
    fast = rollout_tseg(tree, p, fit)
    slow = _reference_rollout(tree, p, fit)
    assert np.array_equal(fast, slow), (fast[:5], slow[:5])


def test_no_illegal_jumps():
    rng = np.random.default_rng(11)
    n, t, c = 300, 10, 9
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    for i, y in enumerate(labels):
        for k in range(t):
            logits[i, k, y] += 0.5 * k
    p = _softmax(logits)
    tree = build_confusion_tree(p, labels)
    parent = np.asarray(tree.parent, dtype=np.int32)
    depths = _depths(tree)
    fit = fit_tseg(tree, p, labels, risk_target=0.1)
    traj = rollout_tseg(tree, p, fit)
    # hold-or-descend: depth non-decreasing, and cur is descendant-or-self of prev
    for i in range(n):
        for a, b in zip(traj[i, :-1], traj[i, 1:]):
            assert depths[b] >= depths[a]
            node = int(b)
            legal = b == a
            while node > 0 and not legal:
                node = int(parent[node])
                legal = node == a
            assert legal, (a, b)


def test_calibration_diagnostics_and_budget():
    rng = np.random.default_rng(3)
    n, t, c = 400, 10, 8
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    for i, y in enumerate(labels):
        for k in range(t):
            logits[i, k, y] += 0.6 * k
    p = _softmax(logits)
    tree = build_confusion_tree(p, labels)
    fit, diag = fit_tseg_with_diagnostics(tree, p, labels, risk_target=0.1)
    assert diag["n_cells"] > 0
    # cells that collected events and were budget-feasible should respect alpha
    for key, cell in diag["cells"].items():
        if cell["coverage"] > 0 and cell["budget_ok"]:
            assert cell["wrong_rate"] <= 0.1 + 1e-6


def test_monotone_project():
    rng = np.random.default_rng(1)
    n, t, c = 40, 5, 4
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    p = _softmax(logits)
    tree = build_confusion_tree(p, labels)
    ind = np.tile(tree.leaf_indices[labels][:, None], (1, t))
    ind[:, 0] = 0
    proj = monotone_project_tree(tree, ind)
    assert proj.shape == ind.shape


def test_per_sample_aucst_consistency():
    rng = np.random.default_rng(5)
    n, t, c = 60, 6, 5
    logits = rng.normal(size=(n, t, c))
    labels = rng.integers(0, c, size=n)
    p = _softmax(logits)
    tree = build_confusion_tree(p, labels)
    fit = fit_tseg(tree, p, labels, risk_target=0.2)
    traj = rollout_tseg(tree, p, fit)
    scores = per_sample_aucst_hierarchical(tree, traj, labels, [1, 2, 3, 4, 5, 6])
    assert scores.shape == (n,)
    assert np.isfinite(scores).all()
