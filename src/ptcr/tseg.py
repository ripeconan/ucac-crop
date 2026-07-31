"""Taxonomy Sequential Evidence Gating (TSEG).

A causal hold/descend policy whose decision state is the currently published
tree node and whose action gate is a *sibling relative-evidence* test, not a
global confidence threshold.

Calibration is source-only and risk-matched: for every (depth, time) cell we
collect the would-be descend events along each validation sample's predicted
path and choose the sibling log-likelihood-ratio / mass floor that keeps the
empirical wrong-descend rate at or below a target risk level ``alpha`` while
maximising correct coverage.  This is the procedure specified by the TSEG
design note (``PARADIGM_TSEG_2026-07-27.md``); it is deliberately not a grid
search over deployed AUCST, so it cannot be dismissed as threshold tuning.

The rollout is vectorised over samples: at each cutoff we pre-compute node
masses and per-internal-node sibling gates with a few numpy reductions, then
settle each sample to its gate-fixed-point with a depth-bounded loop.  This
replaces the per-sample Python loops of the killed smoke prototype and makes
full-matrix evaluation feasible in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptcr.confusion_tree import FlatLabelTree
from ptcr.hsc import HcatHierarchy


@dataclass(frozen=True)
class TsegFit:
    """Per-(depth, time) sibling-LR and mass gates, source-risk calibrated."""

    lr_thresholds: np.ndarray  # [max_depth+1, n_times]
    mass_floors: np.ndarray  # [max_depth+1, n_times]
    risk_target: float
    max_depth: int
    n_times: int
    n_nodes: int
    mode: str


# ---------------------------------------------------------------------------
# tree adapters
# ---------------------------------------------------------------------------


def _children_table(tree: FlatLabelTree | HcatHierarchy) -> list[list[int]]:
    if isinstance(tree, FlatLabelTree):
        return [list(ch) for ch in tree.children]
    children: list[list[int]] = [[] for _ in range(len(tree.nodes))]
    for node in range(1, len(tree.nodes)):
        parent = int(tree.parent[node])
        if parent >= 0:
            children[parent].append(node)
    return children


def _depths(tree: FlatLabelTree | HcatHierarchy) -> np.ndarray:
    return np.asarray(tree.depths, dtype=np.int16)


def _node_probs(tree: FlatLabelTree | HcatHierarchy, posterior_t: np.ndarray) -> np.ndarray:
    return np.asarray(tree.node_probabilities(posterior_t), dtype=np.float64)


def _desc_and_info(tree: FlatLabelTree | HcatHierarchy) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(tree.descendants, dtype=bool),
        np.asarray(tree.information_coverage, dtype=np.float64),
    )


def _parent_array(tree: FlatLabelTree | HcatHierarchy) -> np.ndarray:
    return np.asarray(tree.parent, dtype=np.int32)


# ---------------------------------------------------------------------------
# vectorised sibling gates
# ---------------------------------------------------------------------------


def _sibling_lr_reference(mass_i: np.ndarray, children: list[int]) -> tuple[float, int, float]:
    """Naive per-sample sibling LR for tests/reference only.

    Returns ``(lr, best_child, best_mass)`` for one sample's set of child
    node masses.  Mirrors :func:`_sibling_gates` so the vectorised rollout can
    be checked against a brute-force reference.
    """

    if not children:
        return 0.0, -1, 0.0
    if len(children) == 1:
        c = children[0]
        m = float(mass_i[c])
        other = max(1.0 - m, 1e-12)
        return float(np.log(max(m, 1e-12)) - np.log(other)), c, m
    masses = np.array([mass_i[c] for c in children], dtype=np.float64)
    order = np.argsort(masses)
    best_i = int(order[-1])
    second = float(masses[order[-2]])
    best_m = float(masses[best_i])
    lr = float(np.log(max(best_m, 1e-12)) - np.log(max(second, 1e-12)))
    return lr, children[best_i], best_m


def _sibling_mass_stats(mass_t: np.ndarray, idx: np.int32):
    """Return per-sample (best_mass, second_mass, best_local_index) for the
    children in ``idx``."""

    cm = mass_t[:, idx]  # [N, k]
    if cm.shape[1] == 1:
        best_m = cm[:, 0]
        second_m = np.maximum(1.0 - best_m, 1e-12)
        local = np.zeros(mass_t.shape[0], dtype=np.int32)
    elif cm.shape[1] == 2:
        a = cm[:, 0]
        b = cm[:, 1]
        take_a = a >= b
        best_m = np.where(take_a, a, b)
        second_m = np.where(take_a, b, a)
        local = np.where(take_a, 0, 1).astype(np.int32)
    else:
        part = np.partition(cm, -2, axis=1)
        best_m = part[:, -1]
        second_m = part[:, -2]
        local = np.argmax(cm, axis=1)
    return best_m, second_m, local


def _sibling_gates(
    mass_t: np.ndarray, children: list[list[int]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample (best_child, lr, best_mass, has_children) for every node.

    Returns four arrays of shape [n_nodes, n_samples].  Internal nodes carry
    the argmax sibling, its log-likelihood ratio over the runner-up and its
    mass; leaf rows have has_children=False and are never read.
    """

    n_nodes = len(children)
    n_samples = mass_t.shape[0]
    best_child = np.zeros((n_nodes, n_samples), dtype=np.int32)
    lr = np.zeros((n_nodes, n_samples), dtype=np.float64)
    best_mass = np.zeros((n_nodes, n_samples), dtype=np.float64)
    has_children = np.zeros(n_nodes, dtype=bool)
    for v, ch in enumerate(children):
        if not ch:
            continue
        has_children[v] = True
        idx = np.asarray(ch, dtype=np.int32)
        best_m, second_m, local = _sibling_mass_stats(mass_t, idx)
        lr[v, :] = np.log(np.maximum(best_m, 1e-12)) - np.log(
            np.maximum(second_m, 1e-12)
        )
        best_mass[v, :] = best_m
        best_child[v, :] = idx[local]
    return best_child, lr, best_mass, has_children


def _settle(
    held: np.ndarray,
    children: list[list[int]],
    depths: np.ndarray,
    best_child: np.ndarray,
    lr: np.ndarray,
    best_mass: np.ndarray,
    has_children: np.ndarray,
    lr_th: np.ndarray,
    mass_th: np.ndarray,
    t: int,
    *,
    horizon: bool,
) -> np.ndarray:
    """Advance held nodes by repeatedly applying the descend gate.

    Thresholds are recomputed each pass from the *current* held depth, so a
    sample may descend several levels within one cutoff as long as every level
    independently clears its (depth, time) gate.  This is consistent with the
    per-(depth, time) risk calibration, which pools events assuming a sample
    can sit at any depth at any cutoff.
    """

    rows = np.arange(held.shape[0])
    max_iter = int(depths.max()) + 2
    single_child_cache: dict[int, bool] = {}
    for _ in range(max_iter):
        v = held
        d = depths[v]
        can = has_children[v]
        tau = lr_th[d, t]
        floor = mass_th[d, t]
        finite = np.isfinite(tau)
        tau_s = np.where(finite, tau, np.inf)
        floor_s = np.where(finite, floor, 1.01)
        if not horizon:
            descend = (
                can
                & (lr[v, rows] >= tau_s)
                & (best_mass[v, rows] >= floor_s)
            )
        else:
            # horizon: descend while the best child holds a majority, or the
            # node has a single child (deterministic refinement).
            single = np.zeros(held.shape[0], dtype=bool)
            need = np.unique(v[can])
            for node in need:
                if node not in single_child_cache:
                    single_child_cache[node] = len(children[int(node)]) == 1
                if single_child_cache[node]:
                    single |= v == node
            descend = can & (
                (best_mass[v, rows] >= np.maximum(0.5 * floor_s, 0.5))
                | single
            )
        if not descend.any():
            break
        held = np.where(descend, best_child[v, rows], held)
    return held


# ---------------------------------------------------------------------------
# risk calibration
# ---------------------------------------------------------------------------


def _select_threshold(
    lr_pool: np.ndarray,
    mass_pool: np.ndarray,
    wrong_pool: np.ndarray,
    risk_target: float,
    *,
    lr_grid: np.ndarray,
    mass_grid: np.ndarray,
) -> tuple[float, float, dict[str, float]]:
    """Maximise correct-descend coverage subject to wrong-descend rate <= alpha.

    If no threshold satisfies the budget with positive coverage, fall back to
    the most conservative gate (highest lr / mass), which yields the fewest and
    safest descends rather than blocking the cell entirely.
    """

    if lr_pool.size == 0:
        return float("inf"), 1.01, {"coverage": 0.0, "wrong_rate": 0.0, "budget_ok": False}
    best_tau = float(lr_grid[-1])
    best_rho = float(mass_grid[-1])
    best_cov = -1
    best_wrong = float(wrong_pool.mean())
    budget_ok = best_wrong <= risk_target
    for tau in lr_grid:
        ge_tau = lr_pool >= tau
        for rho in mass_grid:
            mask = ge_tau & (mass_pool >= rho)
            count = int(mask.sum())
            if count == 0:
                continue
            wrong = float(wrong_pool[mask].mean())
            if wrong <= risk_target + 1e-9 and count > best_cov:
                best_cov = count
                best_tau = float(tau)
                best_rho = float(rho)
                best_wrong = wrong
                budget_ok = True
    if best_cov < 0:
        mask = (lr_pool >= best_tau) & (mass_pool >= best_rho)
        count = int(mask.sum())
        best_wrong = float(wrong_pool[mask].mean()) if count else float(wrong_pool.mean())
        budget_ok = False
        best_cov = count
    return best_tau, best_rho, {
        "coverage": float(best_cov) / lr_pool.size,
        "wrong_rate": best_wrong,
        "budget_ok": bool(budget_ok),
    }


def _collect_pools(
    tree: FlatLabelTree | HcatHierarchy,
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    time_varying: bool = True,
) -> tuple[dict[tuple[int, int], list[np.ndarray]], list[int], int, int]:
    """Collect per-(depth, time) descend-event pools along predicted paths.

    With ``time_varying=False`` events are pooled by depth only (time key -1),
    yielding a time-invariant per-depth gate that regularises the 142-cell v0
    calibration down to one threshold per tree depth.
    """

    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    n_samples, n_times, _n_classes = values.shape
    children = _children_table(tree)
    depths = _depths(tree)
    max_depth = int(depths.max())
    desc, _info = _desc_and_info(tree)
    desc_f = desc.astype(np.float64)
    internal_nodes = [v for v, ch in enumerate(children) if ch]
    pools: dict[tuple[int, int], list[np.ndarray]] = {}
    for t in range(n_times):
        post_t = values[:, t]
        mass_t = post_t @ desc_f.T
        mass_t[:, 0] = 1.0
        pred_leaf = post_t.argmax(axis=1)
        for v in internal_nodes:
            on_path = desc[v, pred_leaf]
            if not on_path.any():
                continue
            idx = np.asarray(children[v], dtype=np.int32)
            best_m, second_m, local = _sibling_mass_stats(mass_t, idx)
            lr_vals = np.log(np.maximum(best_m, 1e-12)) - np.log(
                np.maximum(second_m, 1e-12)
            )
            best_child_nodes = idx[local]
            wrong = ~desc[best_child_nodes, targets]
            d = int(depths[v])
            cell = (d, t if time_varying else -1)
            slot = pools.get(cell)
            if slot is None:
                pools[cell] = [
                    lr_vals[on_path].astype(np.float64),
                    best_m[on_path].astype(np.float64),
                    wrong[on_path].astype(np.float64),
                ]
            else:
                slot[0] = np.concatenate([slot[0], lr_vals[on_path]])
                slot[1] = np.concatenate([slot[1], best_m[on_path]])
                slot[2] = np.concatenate([slot[2], wrong[on_path]])
    return pools, internal_nodes, max_depth, n_times


def _calibrate_pools(
    pools: dict[tuple[int, int], list[np.ndarray]],
    max_depth: int,
    n_times: int,
    risk_target: float,
    lr_grid: np.ndarray,
    mass_grid: np.ndarray,
    children: list[list[int]],
    tree: FlatLabelTree | HcatHierarchy,
) -> tuple[TsegFit, dict[str, dict[str, float]]]:
    lr_th = np.full((max_depth + 1, n_times), float("inf"), dtype=np.float64)
    mass_th = np.full((max_depth + 1, n_times), 1.01, dtype=np.float64)
    diagnostics: dict[str, dict[str, float]] = {}
    for (d, t), (lrv, mv, wv) in pools.items():
        tau, rho, cell_info = _select_threshold(
            lrv, mv, wv, risk_target, lr_grid=lr_grid, mass_grid=mass_grid
        )
        if t == -1:
            # depth-only: broadcast the per-depth gate across all cutoffs
            lr_th[d, :] = tau
            mass_th[d, :] = rho
            diagnostics[f"d{d}"] = cell_info
        else:
            lr_th[d, t] = tau
            mass_th[d, t] = rho
            diagnostics[f"d{d}_t{t}"] = cell_info
    # A cell with no collected events stays at (inf, 1.01) -> never descend.
    # Allow a permissive fallback at the final cutoff so the season does not
    # end at ROOT for any depth that was never calibrated.
    for d in range(max_depth + 1):
        if not np.isfinite(lr_th[d, -1]):
            lr_th[d, -1] = 0.0
            mass_th[d, -1] = 0.2
    fit = TsegFit(
        lr_thresholds=lr_th,
        mass_floors=mass_th,
        risk_target=float(risk_target),
        max_depth=max_depth,
        n_times=n_times,
        n_nodes=len(children),
        mode="flat_label_tree" if isinstance(tree, FlatLabelTree) else "hcat",
    )
    return fit, diagnostics


def fit_tseg(
    tree: FlatLabelTree | HcatHierarchy,
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.1,
    lr_grid: np.ndarray | None = None,
    mass_grid: np.ndarray | None = None,
    time_varying: bool = True,
) -> TsegFit:
    """Calibrate per-(depth, time) sibling gates on source validation labels.

    Descend candidates are collected along each sample's predicted (argmax)
    path, which is exactly the path the rollout follows: at node ``v`` the
    best child is the one containing the argmax leaf.  A descend is counted
    wrong when the true leaf is not under that best child.
    """

    fit, _diag = fit_tseg_with_diagnostics(
        tree,
        posterior,
        labels,
        risk_target=risk_target,
        lr_grid=lr_grid,
        mass_grid=mass_grid,
        time_varying=time_varying,
    )
    return fit


def fit_tseg_with_diagnostics(
    tree: FlatLabelTree | HcatHierarchy,
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.1,
    lr_grid: np.ndarray | None = None,
    mass_grid: np.ndarray | None = None,
    time_varying: bool = True,
) -> tuple[TsegFit, dict[str, object]]:
    """Same as :func:`fit_tseg` but also returns per-cell calibration info."""

    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 3 or targets.shape != (values.shape[0],):
        raise ValueError("posterior/labels shape mismatch")
    lr_grid = np.asarray(
        lr_grid if lr_grid is not None else np.linspace(0.0, 3.0, 25), dtype=np.float64
    )
    mass_grid = np.asarray(
        mass_grid if mass_grid is not None else np.linspace(0.2, 0.95, 20),
        dtype=np.float64,
    )
    pools, internal_nodes, max_depth, n_times = _collect_pools(
        tree, values, targets, time_varying=time_varying
    )
    children = _children_table(tree)
    fit, diagnostics = _calibrate_pools(
        pools,
        max_depth,
        n_times,
        risk_target,
        lr_grid,
        mass_grid,
        children,
        tree,
    )
    budget_feasible = sum(1 for v in diagnostics.values() if v["budget_ok"])
    return fit, {
        "cells": diagnostics,
        "lr_grid": lr_grid,
        "mass_grid": mass_grid,
        "n_internal_nodes": len(internal_nodes),
        "n_cells": len(diagnostics),
        "budget_feasible_cells": budget_feasible,
        "time_varying": bool(time_varying),
    }


# ---------------------------------------------------------------------------
# v1: held-out risk selection (regularise + transfer-robust operating point)
# ---------------------------------------------------------------------------


def _cluster_split(clusters: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Cluster-safe boolean mask selecting ~frac of clusters for calibration."""

    clusters = np.asarray(clusters)
    unique = np.unique(clusters)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique))
    n_cal = max(1, int(round(len(unique) * frac)))
    cal_set = set(unique[perm[:n_cal]].tolist())
    return np.array([c in cal_set for c in clusters], dtype=bool)


def fit_tseg_v1(
    tree: FlatLabelTree | HcatHierarchy,
    posterior: np.ndarray,
    labels: np.ndarray,
    clusters: np.ndarray,
    cutoffs: list[int],
    *,
    select_grid: tuple[float, ...] = (0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20),
    wrong_penalty: float = 1.0,
    wrong_budget: float = 0.10,
    calib_frac: float = 0.7,
    seed: int = 42,
    time_varying: bool = False,
    project: bool = False,
) -> tuple[TsegFit, dict[str, object]]:
    """v1: source-only operating-point selection on a held-out cluster split.

    Splits source validation into calibration / selection folds by parcel
    cluster (no leakage), calibrates the per-depth gate at each candidate risk
    level ``alpha`` on the calibration fold, and picks the ``alpha`` maximising
    held-out AUCST under a wrong-branch penalty.  The gate is then refit on the
    full validation at the selected ``alpha``.

    This collapses v0's 142 (depth, time) cells to one threshold per depth
    (``time_varying=False``) and adds a single tuned hyperparameter (alpha)
    selected to generalise, addressing the v0 over-aggression on the target.

    With ``project=True`` the evaluated/selected trajectory is the global
    monotone projection of the per-cutoff gate-passing depth (rollout_tseg_
    projected), matching the HSC projected baseline's post-processing.
    """

    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    clusters = np.asarray(clusters)
    if clusters.shape != (values.shape[0],):
        raise ValueError("clusters must match posterior samples")
    lr_grid = np.linspace(0.0, 3.0, 25)
    mass_grid = np.linspace(0.2, 0.95, 20)
    cal_mask = _cluster_split(clusters, calib_frac, seed)
    cal_post, cal_labels = values[cal_mask], targets[cal_mask]
    sel_post, sel_labels = values[~cal_mask], targets[~cal_mask]
    # Pools depend only on the posterior/tree, not on alpha: collect once per
    # fold and re-calibrate thresholds at each candidate risk level.
    cal_pools, _cal_int, cal_max_depth, cal_n_times = _collect_pools(
        tree, cal_post, cal_labels, time_varying=time_varying
    )
    children = _children_table(tree)
    audit: dict[str, float] = {}
    best_alpha = float(select_grid[0])
    best_score = -1e18
    best_auc = -1.0
    best_wrong = 1.0
    for alpha in select_grid:
        fit_cal, _ = _calibrate_pools(
            cal_pools,
            cal_max_depth,
            cal_n_times,
            alpha,
            lr_grid,
            mass_grid,
            children,
            tree,
        )
        traj = (
            rollout_tseg_projected(tree, sel_post, fit_cal)
            if project
            else rollout_tseg(tree, sel_post, fit_cal)
        )
        metrics = hierarchical_trajectory_metrics(tree, traj, sel_labels, cutoffs)
        auc = metrics["auc_correct_information_time"]
        wrong = metrics["mean_wrong_branch_rate"]
        score = auc - wrong_penalty * max(0.0, wrong - wrong_budget)
        audit[f"{alpha:g}"] = auc
        if score > best_score + 1e-9:
            best_score = score
            best_alpha = float(alpha)
            best_auc = auc
            best_wrong = wrong
    full_pools, _full_int, full_max_depth, full_n_times = _collect_pools(
        tree, values, targets, time_varying=time_varying
    )
    fit, diag = _calibrate_pools(
        full_pools,
        full_max_depth,
        full_n_times,
        best_alpha,
        lr_grid,
        mass_grid,
        children,
        tree,
    )
    return fit, {
        "selected_alpha": best_alpha,
        "heldout_aucst": best_auc,
        "heldout_wrong": best_wrong,
        "alpha_audit": audit,
        "calib_clusters_frac": calib_frac,
        "time_varying": bool(time_varying),
        "project": bool(project),
        "base_diagnostics": diag,
    }


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------


def rollout_tseg(
    tree: FlatLabelTree | HcatHierarchy,
    posterior: np.ndarray,
    fit: TsegFit,
) -> np.ndarray:
    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != fit.n_times:
        raise ValueError("posterior time mismatch")
    n_samples, n_times, _ = values.shape
    children = _children_table(tree)
    depths = _depths(tree)
    has_children = np.zeros(len(children), dtype=bool)
    for v, ch in enumerate(children):
        has_children[v] = bool(ch)
    traj = np.zeros((n_samples, n_times), dtype=np.int32)
    held = np.zeros(n_samples, dtype=np.int32)
    lr_th = fit.lr_thresholds
    mass_th = fit.mass_floors
    for t in range(n_times):
        mass_t = _node_probs(tree, values[:, t])
        best_child, lr, best_mass, _hc = _sibling_gates(mass_t, children)
        held = _settle(
            held,
            children,
            depths,
            best_child,
            lr,
            best_mass,
            has_children,
            lr_th,
            mass_th,
            t,
            horizon=(t == n_times - 1),
        )
        traj[:, t] = held
    return traj


def rollout_tseg_projected(
    tree: FlatLabelTree | HcatHierarchy,
    posterior: np.ndarray,
    fit: TsegFit,
) -> np.ndarray:
    """Per-cutoff gate-passing depth (independent, from ROOT) then global
    monotone projection.

    This mirrors the HSC projected baseline (independent climbing node per
    cutoff, then hold-or-descend projection) so that TSEG and HSC differ only
    in the per-cutoff publishable-depth criterion (sibling-LR gate vs mass
    threshold).  It removes the greedy-settle confound that left v0 dominated
    on the target wrong/AUCST frontier.
    """

    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != fit.n_times:
        raise ValueError("posterior time mismatch")
    n_samples, n_times, _ = values.shape
    children = _children_table(tree)
    depths = _depths(tree)
    has_children = np.zeros(len(children), dtype=bool)
    for v, ch in enumerate(children):
        has_children[v] = bool(ch)
    preferred = np.zeros((n_samples, n_times), dtype=np.int32)
    for t in range(n_times):
        mass_t = _node_probs(tree, values[:, t])
        best_child, lr, best_mass, _hc = _sibling_gates(mass_t, children)
        held = np.zeros(n_samples, dtype=np.int32)  # restart from ROOT per cutoff
        held = _settle(
            held,
            children,
            depths,
            best_child,
            lr,
            best_mass,
            has_children,
            fit.lr_thresholds,
            fit.mass_floors,
            t,
            horizon=False,
        )
        preferred[:, t] = held
    return monotone_project_tree(tree, preferred)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _is_descendant_or_self(
    node: np.ndarray, ancestor: np.ndarray, parent: np.ndarray, max_depth: int
) -> np.ndarray:
    """Vectorised: is ``node`` equal to or below ``ancestor`` in the tree?"""

    legal = node == ancestor
    cur = node.copy()
    for _ in range(max_depth + 1):
        done = legal | (cur == 0)
        if done.all():
            break
        cur = np.where(done, cur, parent[cur])
        legal = legal | (cur == ancestor)
    return legal


def hierarchical_trajectory_metrics(
    tree: FlatLabelTree | HcatHierarchy,
    trajectory: np.ndarray,
    labels: np.ndarray,
    cutoffs: list[int],
) -> dict[str, object]:
    values = np.asarray(trajectory, dtype=np.int32)
    targets = np.asarray(labels)
    desc, info = _desc_and_info(tree)
    n_times = values.shape[1]
    correct = desc[values, targets[:, None]]
    info_t = info[values]
    ci = correct * info_t
    x = np.asarray([0, *cutoffs], dtype=np.float64)
    y = np.asarray([0.0, *ci.mean(axis=0)], dtype=np.float64)
    revisions = (values[:, 1:] != values[:, :-1]).sum(axis=1)
    parent = _parent_array(tree)
    max_depth = int(np.asarray(tree.depths).max())
    # illegal-jump rate over adjacent cutoffs
    illegal = 0.0
    total_steps = n_samples = values.shape[0]
    for t in range(1, n_times):
        prev = values[:, t - 1]
        cur = values[:, t]
        legal = _is_descendant_or_self(cur, prev, parent, max_depth)
        illegal += float((~legal).sum())
    illegal /= max(total_steps * (n_times - 1), 1)
    return {
        "auc_correct_information_time": float(np.trapezoid(y, x) / x[-1]),
        "mean_correct_information": float(ci.mean()),
        "mean_wrong_branch_rate": float((~correct).mean()),
        "mean_revisions": float(revisions.mean()),
        "mean_final_info": float(info_t[:, -1].mean()),
        "final_ancestor_accuracy": float(correct[:, -1].mean()),
        "illegal_jump_rate": float(illegal),
        "per_cutoff_correct_information": {
            str(cutoffs[t]): float(ci[:, t].mean()) for t in range(n_times)
        },
    }


def per_sample_aucst_hierarchical(
    tree: FlatLabelTree | HcatHierarchy,
    trajectory: np.ndarray,
    labels: np.ndarray,
    cutoffs: list[int],
) -> np.ndarray:
    """Per-sample AUCST (time-integrated correct information), for bootstrap."""

    values = np.asarray(trajectory, dtype=np.int32)
    targets = np.asarray(labels)
    desc, info = _desc_and_info(tree)
    correct = desc[values, targets[:, None]]
    ci = (correct * info[values]).astype(np.float64)
    x = np.asarray([0, *cutoffs], dtype=np.float64)
    y = np.concatenate([np.zeros((ci.shape[0], 1)), ci], axis=1)
    # trapezoid per sample, normalised by the calendar horizon
    area = 0.5 * np.sum((y[:, 1:] + y[:, :-1]) * np.diff(x)[None, :], axis=1)
    return area / x[-1]


# ---------------------------------------------------------------------------
# same-tree HSC baselines
# ---------------------------------------------------------------------------


def same_tree_hsc_climbing(
    tree: FlatLabelTree,
    posterior: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Vectorised Climbing rule on a FlatLabelTree: deepest predicted-path node
    whose descendant mass clears ``threshold``."""

    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("need [N,C]")
    desc = np.asarray(tree.descendants, dtype=bool)
    depths = _depths(tree)
    mass = np.asarray(tree.node_probabilities(values), dtype=np.float64)
    eligible = mass >= threshold  # [N, n_nodes]
    pred_leaf = values.argmax(axis=1)
    on_path = desc[:, pred_leaf].T  # [N, n_nodes]
    candidate = eligible & on_path
    candidate[:, 0] = True  # ROOT is always a valid fallback
    score = depths[None, :].astype(np.float64) * candidate
    chosen = np.argmax(score, axis=1)
    return chosen.astype(np.int32)


def monotone_project_tree(
    tree: FlatLabelTree | HcatHierarchy, independent: np.ndarray
) -> np.ndarray:
    """Project per-cutoff node choices onto hold-or-descend trajectories."""

    values = np.asarray(independent, dtype=np.int32)
    if values.ndim != 2:
        raise ValueError("need [N,T]")
    parent = _parent_array(tree)
    depths = _depths(tree)
    max_depth = int(depths.max())
    out = values.copy()
    held = values[:, 0].copy()
    out[:, 0] = held
    for t in range(1, values.shape[1]):
        cand = values[:, t]
        legal = _is_descendant_or_self(cand, held, parent, max_depth)
        descend = legal & (depths[cand] >= depths[held])
        held = np.where(descend, cand, held)
        out[:, t] = held
    return out
