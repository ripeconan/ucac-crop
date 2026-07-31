"""Minimal unified tree--time wait/hold/descend policy.

This is the first proposed-method prototype.  It keeps the encoder posterior
frozen and optimises only the finite-horizon publication policy on the source-
supported tree.  The policy is deliberately not a post-hoc cascade of
independent HSC thresholds and an external flat stopper: the current published
node is part of the state and only legal hold/descend actions are considered
when evaluating continuation value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptcr.hsc import HcatHierarchy


@dataclass(frozen=True)
class TreeTimeFit:
    """Source-fitted continuation tables for a two-level or multi-level tree."""

    n_times: int
    n_bins: int
    # continuation_risk[t, bin] approximates E[future leaf error | max-prob bin]
    # for still being at ROOT after time t (Cat) or at a non-terminal node.
    continuation_risk: np.ndarray
    risk_target: float
    waiting_cost: float
    mode: str


def _bin_edges(n_bins: int) -> np.ndarray:
    if n_bins < 4:
        raise ValueError("n_bins must be at least 4")
    return np.linspace(0.0, 1.0, n_bins + 1)


def _digitize_confidence(confidence: np.ndarray, n_bins: int) -> np.ndarray:
    edges = _bin_edges(n_bins)
    # rightmost edge is inclusive
    bins = np.digitize(np.clip(confidence, 0.0, 1.0 - 1e-12), edges[1:-1], right=False)
    return bins.astype(np.int32)


def fit_cat_tree_time(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    waiting_cost: float,
    risk_target: float = 0.1,
    n_bins: int = 20,
) -> TreeTimeFit:
    """Fit a root/leaf tree--time policy on source validation.

    State is ``ROOT`` until the policy descends to a leaf.  The fitted table
    stores the **advantage of waiting** in confidence bins under an AUCST-aligned
    objective: cumulative correct leaf information minus a waiting penalty.
    Positive continuation means waiting has higher expected cumulative utility
    than descending now; rollout stops when that advantage disappears.
    """

    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 3 or targets.shape != (values.shape[0],):
        raise ValueError("posterior must be [samples,time,classes] with matching labels")
    if waiting_cost < 0 or not 0.0 < risk_target <= 1.0:
        raise ValueError("invalid waiting_cost or risk_target")
    n_samples, n_times, n_classes = values.shape
    if n_times < 2 or n_classes < 2:
        raise ValueError("need at least two times and two classes")

    confidence = values.max(axis=2)
    predicted = values.argmax(axis=2)
    # Immediate correct-information if we descend now and hold forever.
    immediate_correct = (predicted == targets[:, None]).astype(np.float64)
    remaining_steps = np.arange(n_times, 0, -1, dtype=np.float64)
    # Utility of descending at t: correct leaf fills all remaining cutoffs.
    descend_utility = immediate_correct * remaining_steps[None, :]
    # Waiting penalty scaled so cost=0.01 is material over a 12-step horizon.
    step_penalty = waiting_cost * n_times

    continuation = np.zeros((n_times - 1, n_bins), dtype=np.float64)
    # future_value[s] = optimal expected remaining cumulative utility from t+1.
    future_value = descend_utility[:, -1].copy()
    for time_index in range(n_times - 2, -1, -1):
        bins = _digitize_confidence(confidence[:, time_index], n_bins)
        wait_utility = -step_penalty + future_value
        descend_now = descend_utility[:, time_index]
        # Advantage of waiting over descending now (can be negative).
        wait_advantage = wait_utility - descend_now
        for bin_index in range(n_bins):
            mask = bins == bin_index
            if mask.any():
                continuation[time_index, bin_index] = float(wait_advantage[mask].mean())
            else:
                continuation[time_index, bin_index] = float(wait_advantage.mean())
        future_value = np.maximum(descend_now, wait_utility)

    return TreeTimeFit(
        n_times=n_times,
        n_bins=n_bins,
        continuation_risk=continuation,
        risk_target=float(risk_target),
        waiting_cost=float(waiting_cost),
        mode="cat_root_leaf",
    )


def rollout_cat_tree_time(
    posterior: np.ndarray,
    fit: TreeTimeFit,
) -> np.ndarray:
    """Publish ROOT until a legal descend, then hold the chosen leaf forever.

    Encoding matches Cat flat HSC: 0 = ROOT, leaf class ``c`` as ``c + 1``.
    The Bellman comparison ``stop_risk <= continuation`` is the primary gate.
    ``risk_target`` enters as a soft upper bound only: when continuation already
    prefers stopping, we still require ``stop_risk <= risk_target`` only if the
    fitted continuation itself was built under that operating point as a
    source-selected budget (not a second independent HSC threshold cascade).
    """

    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != fit.n_times:
        raise ValueError("posterior time dimension does not match the fitted policy")
    confidence = values.max(axis=2)
    predicted = values.argmax(axis=2)
    stop_risk = 1.0 - confidence
    trajectory = np.zeros(values.shape[:2], dtype=np.int32)
    locked = np.zeros(len(values), dtype=np.int32)
    for time_index in range(fit.n_times):
        if time_index == fit.n_times - 1:
            # Forced horizon: publish the current argmax leaf if still at ROOT.
            acquire = locked == 0
            locked[acquire] = predicted[acquire, time_index] + 1
        else:
            bins = _digitize_confidence(confidence[:, time_index], fit.n_bins)
            wait_advantage = fit.continuation_risk[time_index, bins]
            # continuation_risk stores wait_advantage; descend when waiting is not
            # better.  Soft risk budget still blocks extremely low-confidence leaves.
            bellman_stop = wait_advantage <= 0.0
            soft_budget = stop_risk[:, time_index] <= fit.risk_target + 0.25
            should_stop = bellman_stop & soft_budget
            acquire = (locked == 0) & should_stop
            locked[acquire] = predicted[acquire, time_index] + 1
        trajectory[:, time_index] = locked
    return trajectory


def fit_hcat_tree_time(
    hierarchy: HcatHierarchy,
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    waiting_cost: float,
    risk_target: float = 0.1,
    n_bins: int = 20,
) -> TreeTimeFit:
    """Fit multi-level hold/descend continuation on source validation labels.

    The state feature is the confidence of the currently deepest safe node on
    the predicted leaf path.  Continuation estimates the expected future
    one-step Bayes risk of remaining at a non-leaf publication.
    """

    values = np.asarray(posterior, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 3 or targets.shape != (values.shape[0],):
        raise ValueError("posterior/labels shape mismatch")
    if (targets < 0).any() or (targets >= len(hierarchy.classes)).any():
        raise ValueError("HCAT fit labels must be source-supported class indices")
    n_samples, n_times, n_classes = values.shape
    if n_classes != len(hierarchy.classes):
        raise ValueError("posterior class count does not match hierarchy")

    # Per-time climbing-style deepest node on argmax path with conf >= 1-risk.
    depth = hierarchy.depths
    info = hierarchy.information_coverage
    continuation = np.zeros((n_times - 1, n_bins), dtype=np.float64)

    node_conf = np.empty((n_samples, n_times), dtype=np.float64)
    node_pred = np.empty((n_samples, n_times), dtype=np.int32)
    for time_index in range(n_times):
        probabilities = hierarchy.node_probabilities(values[:, time_index])
        # deepest legal node on predicted leaf path with conf >= 1 - risk_target
        threshold = 1.0 - risk_target
        node_pred[:, time_index] = hierarchy.climbing(
            values[:, time_index], threshold, probabilities
        )
        rows = np.arange(n_samples)
        node_conf[:, time_index] = probabilities[rows, node_pred[:, time_index]]

    # Future risk proxy: wrong-branch indicator of the myopic climbing node.
    wrong = np.empty((n_samples, n_times), dtype=np.float64)
    for time_index in range(n_times):
        wrong[:, time_index] = (
            ~hierarchy.descendants[node_pred[:, time_index], targets]
        ).astype(np.float64)

    future_value = wrong[:, -1].copy()
    for time_index in range(n_times - 2, -1, -1):
        bins = _digitize_confidence(node_conf[:, time_index], n_bins)
        # Hold/wait value keeps current wrong-branch risk and pays waiting cost
        # for the option to refine later.
        wait_cost_to_go = waiting_cost + future_value
        # Descend/myopic value is the current climbing wrong-branch risk.
        optimal = np.minimum(wrong[:, time_index], wait_cost_to_go)
        for bin_index in range(n_bins):
            mask = bins == bin_index
            continuation[time_index, bin_index] = float(
                wait_cost_to_go[mask].mean() if mask.any() else wait_cost_to_go.mean()
            )
        future_value = optimal

    return TreeTimeFit(
        n_times=n_times,
        n_bins=n_bins,
        continuation_risk=continuation,
        risk_target=float(risk_target),
        waiting_cost=float(waiting_cost),
        mode="hcat",
    )


def rollout_hcat_tree_time(
    hierarchy: HcatHierarchy,
    posterior: np.ndarray,
    fit: TreeTimeFit,
) -> np.ndarray:
    """Causal hold-or-descend trajectory under the fitted multi-level policy."""

    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != fit.n_times:
        raise ValueError("posterior time dimension does not match the fitted policy")
    if values.shape[2] != len(hierarchy.classes):
        raise ValueError("posterior class count does not match hierarchy")

    depth = hierarchy.depths
    trajectory = np.zeros(values.shape[:2], dtype=np.int32)
    held = np.zeros(len(values), dtype=np.int32)
    rows = np.arange(len(values))
    for time_index in range(fit.n_times):
        probabilities = hierarchy.node_probabilities(values[:, time_index])
        threshold = 1.0 - fit.risk_target
        myopic = hierarchy.climbing(values[:, time_index], threshold, probabilities)
        myopic_conf = probabilities[rows, myopic]
        myopic_risk = 1.0 - myopic_conf
        if time_index == fit.n_times - 1:
            # Forced final legal refinement: deepest myopic node if it is a
            # legal descendant of the held node; otherwise hold.
            legal = hierarchy.descendants[myopic, values.argmax(axis=2)[:, time_index]]
            # Legal relative to held branch: myopic must be descendant of held
            # or held descendant of myopic (path).  Correct rule: myopic is on
            # the same root-to-leaf path as held and depth(myopic) >= depth(held).
            can_descend = _is_legal_descendant(hierarchy, held, myopic)
            held = np.where(can_descend, myopic, held)
        else:
            bins = _digitize_confidence(myopic_conf, fit.n_bins)
            cont = fit.continuation_risk[time_index, bins]
            want_descend = (
                (myopic_risk <= cont + 1e-12)
                & (myopic_risk <= fit.risk_target + 0.15)
                & (depth[myopic] > depth[held])
                & _is_legal_descendant(hierarchy, held, myopic)
            )
            held = np.where(want_descend, myopic, held)

        trajectory[:, time_index] = held
    return trajectory


def _is_legal_descendant(
    hierarchy: HcatHierarchy, current: np.ndarray, candidate: np.ndarray
) -> np.ndarray:
    """Return whether candidate is current or a descendant of current."""

    current = np.asarray(current, dtype=np.int32)
    candidate = np.asarray(candidate, dtype=np.int32)
    if current.shape != candidate.shape:
        raise ValueError("current and candidate must match")
    # Walk parents from candidate up to root; legal if we meet current.
    legal = current == candidate
    parent = hierarchy.parent
    node = candidate.copy()
    for _ in range(len(hierarchy.nodes)):
        at_root = node <= 0
        node = np.where(at_root, node, parent[node])
        legal |= (~at_root) & (node == current)
        if at_root.all():
            break
    # Also allow current ROOT (0) to accept any candidate.
    legal |= current == 0
    return legal


def _cat_aucst(trajectory: np.ndarray, labels: np.ndarray, n_times: int) -> float:
    published = trajectory > 0
    correct_information = published & ((trajectory - 1) == labels[:, None])
    # Unit-spaced AUCST proxy on validation (cutoffs unknown here).
    y = np.asarray([0.0, *correct_information.mean(axis=0)], dtype=np.float64)
    x = np.arange(n_times + 1, dtype=np.float64)
    return float(np.trapezoid(y, x) / x[-1])


def select_risk_target(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    waiting_cost: float,
    risk_targets: tuple[float, ...] = (0.05, 0.1, 0.2),
    n_bins: int = 20,
    hierarchy: HcatHierarchy | None = None,
) -> tuple[TreeTimeFit, float]:
    """Source-only selection of risk target maximising hierarchical utility."""

    best_fit: TreeTimeFit | None = None
    best_score = float("-inf")
    best_risk = risk_targets[0]
    for risk_target in risk_targets:
        if hierarchy is None:
            fit = fit_cat_tree_time(
                posterior,
                labels,
                waiting_cost=waiting_cost,
                risk_target=risk_target,
                n_bins=n_bins,
            )
            trajectory = rollout_cat_tree_time(posterior, fit)
            published = trajectory > 0
            stop_index = published.argmax(axis=1)
            never = ~published.any(axis=1)
            stop_index = np.where(never, posterior.shape[1] - 1, stop_index)
            leaf_error = (
                published.any(axis=1)
                & (trajectory[np.arange(len(labels)), stop_index] - 1 != labels)
            )
            aucst = _cat_aucst(trajectory, labels, posterior.shape[1])
            # Maximise AUCST while penalising leaf error and late stopping.
            score = aucst - 0.25 * float(leaf_error.mean()) - waiting_cost * float(
                stop_index.mean()
            )
        else:
            fit = fit_hcat_tree_time(
                hierarchy,
                posterior,
                labels,
                waiting_cost=waiting_cost,
                risk_target=risk_target,
                n_bins=n_bins,
            )
            trajectory = rollout_hcat_tree_time(hierarchy, posterior, fit)
            rows = np.arange(len(labels))
            correct = hierarchy.descendants[trajectory, labels[:, None]]
            info = hierarchy.information_coverage[trajectory]
            correct_information = (correct * info).mean()
            wrong = float((~hierarchy.descendants[trajectory[:, -1], labels]).mean())
            score = float(correct_information) - 0.25 * wrong
        if score > best_score:
            best_score = score
            best_fit = fit
            best_risk = risk_target
    if best_fit is None:
        raise RuntimeError("risk-target selection failed")
    return best_fit, best_risk
