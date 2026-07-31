"""Unit tests for the Direction A N0 actionability probe.

Synthetic 4-class tree (ROOT -> internalA{leaf0,leaf1}, internalB{leaf2,leaf3})
with hand-built posteriors that realize a known actionable_release event, used to
check the frozen invariants: shared-state counterfactual routing, release before
the first irreversible wrong, threshold-family without circularity, parcel-group
K-fold disjointness, causal label-free features, the early-gain-fraction formula
and the two wrong-rate calibers.
"""

from __future__ import annotations

import numpy as np

from ptcr.actionability_probe import (
    EARLY_HORIZON,
    FEATURE_NAMES,
    FULL_HORIZON,
    build_features,
    build_geometry,
    compute_actionable,
    group_kfold_by_parcel,
    route_with_labels,
    select_theta_oracle,
    trajectory_metrics_per_parcel,
    _average_precision,
    _monotone_project,
)
from ptcr.confusion_tree import FlatLabelTree
from ptcr.strong_baselines_cache import hsc_independent_grid
from ptcr.train_catcrops_first_passage import _trajectory_for_threshold


def _synthetic_tree() -> FlatLabelTree:
    parent = np.array([-1, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    children = ((1, 2), (3, 4), (5, 6), (), (), (), ())
    descendants = np.array(
        [
            [True, True, True, True],   # 0 ROOT
            [True, True, False, False],  # 1 internalA
            [False, False, True, True],  # 2 internalB
            [True, False, False, False],  # 3 leaf0 (class 0)
            [False, True, False, False],  # 4 leaf1 (class 1)
            [False, False, True, False],  # 5 leaf2 (class 2)
            [False, False, False, True],  # 6 leaf3 (class 3)
        ],
        dtype=bool,
    )
    info = np.array([0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    leaf_indices = np.array([3, 4, 5, 6], dtype=np.int32)
    return FlatLabelTree(
        n_classes=4, n_nodes=7, parent=parent, children=children,
        descendants=descendants, information_coverage=info, leaf_indices=leaf_indices,
    )


def _posteriors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three parcels, four cutoffs. Parcel0 actionable at t=2; parcel1 stable;
    parcel2 prior_harm but not actionable (current cannot help)."""

    # cutoff rows: t0,t1 internalA not yet committed (leaf mass < theta=0.4)
    early = np.array([0.30, 0.30, 0.20, 0.20], dtype=np.float32)
    # history parcel0 flips to leaf1 (wrong, under internalA) at t2
    hist_p0_flip = np.array([0.20, 0.45, 0.20, 0.15], dtype=np.float32)  # argmax=1 -> leaf1 wrong
    # current parcel0 commits to leaf0 (correct) at t2
    curr_p0 = np.array([0.45, 0.20, 0.20, 0.15], dtype=np.float32)  # argmax=0 -> leaf0 correct
    # parcel2: history flips wrong, current points to internalB (cannot descend from A)
    hist_p2_flip = np.array([0.20, 0.45, 0.20, 0.15], dtype=np.float32)
    curr_p2 = np.array([0.15, 0.15, 0.35, 0.35], dtype=np.float32)  # argmax=2/3 internalB, stuck at A

    history = np.stack(
        [
            np.stack([early, early, hist_p0_flip, hist_p0_flip]),  # parcel0
            np.stack([early, early, early, early]),                # parcel1 stable
            np.stack([early, early, hist_p2_flip, hist_p2_flip]),  # parcel2
        ]
    )
    current = np.stack(
        [
            np.stack([early, early, curr_p0, curr_p0]),  # parcel0 actionable
            np.stack([early, early, early, early]),       # parcel1
            np.stack([early, early, curr_p2, curr_p2]),   # parcel2 not actionable
        ]
    )
    labels = np.array([0, 0, 0], dtype=np.int64)  # all true label = class0 (leaf0)
    return history, current, labels


def test_geometry_ancestor_matrix():
    geo = build_geometry(_synthetic_tree())
    anc = geo["anc"]
    assert anc[0, :].all()                      # ROOT is ancestor of all
    assert anc[1, 3] and anc[1, 4]              # internalA ancestor of its leaves
    assert not anc[1, 5] and not anc[1, 6]      # not ancestor of sibling subtree
    assert anc[3, 3] and not anc[3, 4]          # self only for leaves


def test_pipeline_matches_reference_implementation():
    """Local grid+monotone projection must equal _trajectory_for_threshold."""

    rng = np.random.default_rng(0)
    tree = _synthetic_tree()
    post = rng.dirichlet(np.ones(4), size=(5, 4)).astype(np.float32)  # [N=5, T=4, C=4]
    post = post / post.sum(axis=2, keepdims=True)
    geo = build_geometry(tree)
    for theta in (0.2, 0.4, 0.6):
        indep = hsc_independent_grid(tree, post, np.array([theta]))[0]
        mine = _monotone_project(indep, geo)
        ref = _trajectory_for_threshold(tree, post, theta)
        assert np.array_equal(mine, ref.astype(np.int64)), f"pipeline drift at theta={theta}"


def test_actionable_release_happens_before_first_wrong():
    tree = _synthetic_tree()
    geo = build_geometry(tree)
    history, current, labels = _posteriors()
    theta = 0.4
    h_indep = hsc_independent_grid(tree, history, np.array([theta]))[0]
    c_indep = hsc_independent_grid(tree, current, np.array([theta]))[0]
    signals = compute_actionable(h_indep, c_indep, labels, geo)

    # parcel0: actionable at t=2, release before any wrong publish
    assert signals["release_time"][0] == 2
    assert signals["prior_harm"][0, 2]
    assert signals["actionable"][0, 2]
    assert not signals["prior_harm"][0, :2].any()    # no harm before release
    # parcel1: stable, never at risk of harm
    assert signals["release_time"][1] == -1
    assert not signals["actionable"][1].any()
    # parcel2: prior_harm but not actionable (current cannot reach a better node)
    assert signals["prior_harm"][2, 2]
    assert not signals["actionable"][2].any()
    assert signals["release_time"][2] == -1


def test_oracle_release_keeps_parcel_correct():
    tree = _synthetic_tree()
    geo = build_geometry(tree)
    history, current, labels = _posteriors()
    theta = 0.4
    h_indep = hsc_independent_grid(tree, history, np.array([theta]))[0]
    c_indep = hsc_independent_grid(tree, current, np.array([theta]))[0]
    signals = compute_actionable(h_indep, c_indep, labels, geo)

    released = route_with_labels(h_indep, c_indep, labels, signals["actionable"], geo)
    unreleased = route_with_labels(h_indep, c_indep, labels, np.zeros_like(signals["actionable"]), geo)

    # With the oracle release, parcel0 never publishes a wrong branch.
    assert not released["ever_wrong"][0]
    assert released["released"][0]
    # Without release, parcel0 follows history into the wrong branch.
    assert unreleased["ever_wrong"][0]
    # parcel2 is never released (not actionable) and goes wrong under both.
    assert not released["released"][2]
    assert released["ever_wrong"][2]


def test_irreversibility_blocks_late_release():
    """A release mask that fires only after a wrong publish cannot repair it."""

    tree = _synthetic_tree()
    geo = build_geometry(tree)
    history, current, labels = _posteriors()
    theta = 0.4
    h_indep = hsc_independent_grid(tree, history, np.array([theta]))[0]
    c_indep = hsc_independent_grid(tree, current, np.array([theta]))[0]
    late = np.zeros((3, 4), dtype=bool)
    late[0, 3] = True  # try to release parcel0 one cutoff after the wrong publish
    routed = route_with_labels(h_indep, c_indep, labels, late, geo)
    assert routed["ever_wrong"][0]            # already wrong at t=2, cannot recover
    assert not routed["released"][0]          # release suppressed (off-path by t=3)


def test_theta_oracle_no_circularity_and_feasible():
    tree = _synthetic_tree()
    geo = build_geometry(tree)
    rng = np.random.default_rng(1)
    history = rng.dirichlet(np.ones(4), size=(40, 4)).astype(np.float32)
    current = rng.dirichlet(np.ones(4), size=(40, 4)).astype(np.float32)
    history = history / history.sum(axis=2, keepdims=True)
    current = current / current.sum(axis=2, keepdims=True)
    labels = rng.integers(0, 4, size=40)
    out = select_theta_oracle(history, current, labels, tree, geo, risk_limit=0.5)
    assert out["theta_oracle"] in [float(t) for t in np.linspace(0.01, 0.99, 99)]
    assert any(row["theta"] == out["theta_oracle"] for row in out["frontier"])
    # every frontier row was simulated from its own labels (no shared mutable state)
    assert len(out["frontier"]) == 99


def test_group_kfold_parcel_disjoint_and_deterministic():
    ids = np.arange(100, dtype=np.int64)
    folds_a = group_kfold_by_parcel(ids, 5, seed=20260729)
    folds_b = group_kfold_by_parcel(ids, 5, seed=12345)
    assert np.array_equal(folds_a, folds_b)          # pure function of parcel id
    assert set(np.unique(folds_a).tolist()) == {0, 1, 2, 3, 4}
    # each parcel belongs to exactly one fold (vector is a single assignment)
    assert folds_a.ndim == 1 and len(folds_a) == len(ids)


def test_features_are_causal_and_label_free():
    tree = _synthetic_tree()
    history, current, _labels = _posteriors()
    previous_class = np.array([1, 1, 0], dtype=np.int64)  # parcel0/1 known prior class0
    feats = build_features(history, current, previous_class, tree)
    assert feats.shape == (3, 4, len(FEATURE_NAMES))
    # build_features must not accept labels at all (signature has no labels param)
    import inspect
    assert "labels" not in inspect.signature(build_features).parameters
    # feature at cutoff t must not change when future posteriors are perturbed
    perturbed = history.copy()
    perturbed[:, 3, :] = 0.0
    feats2 = build_features(perturbed, current, previous_class, tree)
    assert np.allclose(feats[:, :3, :], feats2[:, :3, :], atol=1e-6)


def test_wrong_calibers_are_distinct():
    tree = _synthetic_tree()
    geo = build_geometry(tree)
    history, current, labels = _posteriors()
    theta = 0.4
    h_indep = hsc_independent_grid(tree, history, np.array([theta]))[0]
    c_indep = hsc_independent_grid(tree, current, np.array([theta]))[0]
    routed = route_with_labels(h_indep, c_indep, labels, np.zeros((3, 4), bool), geo)
    metrics = trajectory_metrics_per_parcel(routed["traj"], labels, geo)
    # parcel1 is correct at every cutoff -> mean_wrong 0 and ever_wrong False
    assert metrics["mean_wrong"][1] == 0.0
    assert not metrics["ever_wrong"][1]
    # parcel0 goes wrong only at t=2,3 -> mean_wrong 0.5 but ever_wrong True
    assert abs(metrics["mean_wrong"][0] - 0.5) < 1e-6
    assert metrics["ever_wrong"][0]


def test_average_precision_bounds():
    labels = np.array([1, 1, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    ap = _average_precision(labels, scores)
    assert 0.0 <= ap <= 1.0
    # perfect ranking (all positives above all negatives) -> AP 1.0
    perfect = _average_precision(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.7, 0.6]))
    assert abs(perfect - 1.0) < 1e-9
    # anti-ranked -> low AP
    worst = _average_precision(np.array([1, 1, 0, 0]), np.array([0.1, 0.2, 0.9, 0.8]))
    assert worst < 0.6


def _build_synthetic_expert_dirs(tmp_path, tree, actionable_fraction=0.4, seed=7):
    """Write two expert run dirs + context + tree artifact with a known actionable
    signal so the full run_n0a orchestration can be exercised end-to-end."""

    from ptcr.actionability_probe import N_CUTOFFS
    from ptcr.confusion_tree import save_tree_artifact

    rng = np.random.default_rng(seed)
    n_classes = tree.n_classes
    n_sel, n_eval = 60, 60

    def make_split(n):
        labels = rng.integers(0, n_classes, size=n)
        actionable = rng.random(n) < actionable_fraction
        history = np.zeros((n, N_CUTOFFS, n_classes), dtype=np.float32)
        current = np.zeros((n, N_CUTOFFS, n_classes), dtype=np.float32)
        for i in range(n):
            label = int(labels[i])
            other = (label + 1) % n_classes
            for t in range(N_CUTOFFS):
                early = t < 6
                # history: ambiguous early; after t=6 flips to the wrong sibling
                # only on actionable parcels, else stays correct.
                h_peak = other if (actionable[i] and not early) else label
                hb = np.full(n_classes, 0.05, dtype=np.float32)
                hb[h_peak] = 0.40 if early else 0.65
                if early:
                    hb[label] = 0.40
                history[i, t] = hb / hb.sum()
                # current: always correct (peaked on true label after t=6).
                cb = np.full(n_classes, 0.05, dtype=np.float32)
                cb[label] = 0.40 if early else 0.65
                current[i, t] = cb / cb.sum()
        return history, current, labels, actionable

    hist_sel, curr_sel, lab_sel, _ = make_split(n_sel)
    hist_eval, curr_eval, lab_eval, _ = make_split(n_eval)

    def to_logits(post):
        return np.log(np.clip(post, 1e-9, 1.0)).astype(np.float32)

    ref_dir = tmp_path / "ref"
    rel_dir = tmp_path / "rel"
    ref_dir.mkdir()
    rel_dir.mkdir()
    np.savez_compressed(
        ref_dir / "source_prefix_logits.npz",
        selection_logits=to_logits(hist_sel), selection_labels=lab_sel.astype(np.int64),
        evaluation_logits=to_logits(hist_eval), evaluation_labels=lab_eval.astype(np.int64),
    )
    np.savez_compressed(
        rel_dir / "source_prefix_logits.npz",
        selection_logits=to_logits(curr_sel), selection_labels=lab_sel.astype(np.int64),
        evaluation_logits=to_logits(curr_eval), evaluation_labels=lab_eval.astype(np.int64),
    )
    selection_idx = np.arange(n_sel, dtype=np.int64)
    heldout_idx = np.arange(n_sel, n_sel + n_eval, dtype=np.int64)
    for run_dir in (ref_dir, rel_dir):
        np.savez_compressed(
            run_dir / "source_development_partition.npz",
            selection_indices=selection_idx, heldout_source_indices=heldout_idx,
        )
    context = np.zeros((n_sel + n_eval, 5), dtype=np.float32)
    context[:n_sel, 0] = lab_sel + 1            # previous_class = same as current (stable)
    context[n_sel:, 0] = lab_eval + 1
    context_root = tmp_path / "context"
    context_root.mkdir()
    np.save(context_root / "context.npy", context)
    tree_path = tmp_path / "tree.npz"
    save_tree_artifact(tree_path, tree, metadata={"tree_fingerprint": None})
    return ref_dir, rel_dir, context_root, tree_path


def _run_smoke(tmp_path):
    from ptcr.actionability_probe import run_n0a

    tree = _synthetic_tree()
    ref_dir, rel_dir, context_root, tree_path = _build_synthetic_expert_dirs(tmp_path, tree)
    return run_n0a(
        ref_dir, rel_dir, context_root, tree_path, tmp_path / "out", device="cpu",
    )


def test_run_n0a_smoke_end_to_end(tmp_path):
    result = _run_smoke(tmp_path)
    # sanity gate: pipeline reproduced the cached reference aggregate
    for split in ("selection", "evaluation"):
        sanity = result["sanity_reproduction"][split]
        assert abs(sanity["pipeline_aggregate"]["aucst"] - sanity["cached_aggregate"]["aucst"]) < 1e-6
    gate = result["gate"]
    assert "G1_oracle" in gate and "decision_branch" in gate
    assert result["provenance"]["target_data_read"] is False
    assert 0.0 <= result["stable_false_release_rate"] <= 1.0
    # stratified + bootstrap sections are populated for the formatter
    assert "previous_same" in result["stratified_deltas"]
    assert "ci95_low" in result["bootstrap_ci"]["oracle_aucst_delta"]


def test_summarize_formats_verdict(tmp_path):
    from ptcr.summarize_actionability_probe import build_gate_verdict, build_markdown

    result = _run_smoke(tmp_path)
    verdict = build_gate_verdict(result)
    assert "decision_branch" in verdict and "key_numbers" in verdict
    markdown = build_markdown(result)
    assert "G1_oracle" in markdown and "decision_branch" in markdown
    assert "previous_same" in markdown


def test_early_gain_fraction_formula():
    """early_gain_fraction must equal (180 * early_delta)/(364 * full_delta)."""

    from ptcr.actionability_probe import _assemble_result

    def mock_eval(aucst, early_aucst):
        per = {
            "aucst": np.array([aucst], dtype=np.float64),
            "early_aucst": np.array([early_aucst], dtype=np.float64),
            "mean_wrong": np.array([0.0]),
            "early_wrong": np.array([0.0]),
            "ever_wrong": np.array([False]),
            "final_info": np.array([1.0]),
        }
        return {
            "per_parcel": per,
            "released": np.array([False]),
            "aggregate": {k: float(v[0]) for k, v in per.items()},
        }

    reference = mock_eval(0.50, 0.40)
    oracle = mock_eval(0.60, 0.50)       # full_delta 0.10, early_delta 0.10
    probe = mock_eval(0.55, 0.43)        # probe full_delta 0.05, early_delta 0.03
    result = _assemble_result(
        reference_eval=reference, oracle_eval=oracle, probe_eval=probe,
        eval_previous_class=np.array([1]), eval_labels=np.array([0]),
        theta_oracle=0.4, theta_frontier=[], release_threshold=0.5,
        release_reason="x", metrics_by_threshold={}, oof_auc=0.5, oof_auprc=0.5,
        oof_prevalence=0.1, sanity={}, provenance={},
    )
    expected = (EARLY_HORIZON * 0.03) / (FULL_HORIZON * 0.10)
    assert abs(result["early_gain_fraction"] - expected) < 1e-9
    assert abs(result["oracle_recovery_fraction"] - 0.5) < 1e-9
