"""Label-aware upper bounds for richer irreversible hierarchical actions.

This module intentionally contains no learned controller.  It asks whether a
frozen pair of current/history posteriors supports more useful actions than a
binary permanent release.  Labels are used by dynamic programming to construct
an unattainable safety oracle; callers must not describe its output as a
deployable method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .actionability_probe import (
    _monotone_project,
    build_geometry,
    trajectory_metrics_per_parcel,
)
from .train_catcrops_baseline import MONTH_ENDS


ALPHA_GRID = np.asarray([1.0, 0.75, 0.50, 0.25, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class CandidateTables:
    """HSC proposals expressed as positions on each sample's true tree path."""

    alphas: np.ndarray
    path_nodes: np.ndarray          # [N, D], padded with -1
    path_information: np.ndarray    # [N, D], invalid padding is -inf
    path_lengths: np.ndarray        # [N]
    global_nodes: np.ndarray        # [K, N, T], includes wrong-path nodes
    global_positions: np.ndarray    # [K, N, T], -1 when proposal is wrong
    branch_nodes: np.ndarray        # [K, N, T, D], includes wrong-path nodes
    branch_positions: np.ndarray    # [K, N, T, D], -1 when unavailable/wrong


@dataclass(frozen=True)
class OracleResult:
    family: str
    trajectory: np.ndarray
    action_index: np.ndarray        # [N, T], -1 means defer
    alpha_index: np.ndarray         # [N, T], -1 means defer
    used_branch_local: np.ndarray   # [N, T]
    metrics_per_parcel: dict[str, np.ndarray]
    action_summary: dict[str, Any]


def geometric_prior_attenuation(
    history: np.ndarray,
    current: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Return p proportional to history**alpha * current**(1-alpha).

    When ``history`` was formed as ``current * prior**lambda``, this is exactly
    ``current * prior**(alpha*lambda)`` after normalization.
    """

    h = np.asarray(history, dtype=np.float64)
    c = np.asarray(current, dtype=np.float64)
    if h.shape != c.shape or h.ndim != 2:
        raise ValueError("history/current must be paired [N, C] arrays")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    logp = float(alpha) * np.log(np.clip(h, 1e-30, 1.0))
    logp += (1.0 - float(alpha)) * np.log(np.clip(c, 1e-30, 1.0))
    logp -= logp.max(axis=1, keepdims=True)
    values = np.exp(logp)
    values /= values.sum(axis=1, keepdims=True)
    return values.astype(np.float32)


def true_path_table(labels: np.ndarray, geo: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return root-to-leaf node paths for every label, padded to common depth."""

    y = np.asarray(labels, dtype=np.int64)
    desc = geo["desc"]
    depth = geo["depth"]
    info = geo["info"]
    if y.ndim != 1 or np.any((y < 0) | (y >= desc.shape[1])):
        raise ValueError("labels lie outside hierarchy classes")
    class_paths: list[np.ndarray] = []
    for label in range(desc.shape[1]):
        nodes = np.flatnonzero(desc[:, label])
        nodes = nodes[np.argsort(depth[nodes], kind="stable")]
        if len(nodes) == 0 or int(nodes[0]) != 0:
            raise AssertionError(f"label {label} has no root-to-leaf path")
        if len(np.unique(depth[nodes])) != len(nodes):
            raise AssertionError(f"label {label} path has duplicate depths")
        if int(desc[nodes[-1]].sum()) != 1:
            raise AssertionError(f"label {label} path does not end in a leaf")
        class_paths.append(nodes.astype(np.int32))
    maximum = max(map(len, class_paths))
    by_class = np.full((len(class_paths), maximum), -1, dtype=np.int32)
    for label, nodes in enumerate(class_paths):
        by_class[label, : len(nodes)] = nodes
    paths = by_class[y]
    lengths = np.asarray([len(class_paths[int(label)]) for label in y], dtype=np.int16)
    path_info = np.full(paths.shape, -np.inf, dtype=np.float64)
    valid = paths >= 0
    path_info[valid] = info[paths[valid]]
    return paths, path_info, lengths


def _hsc_within_held(
    posterior: np.ndarray,
    held: np.ndarray,
    theta: float,
    geo: dict[str, np.ndarray],
    *,
    batch_size: int = 4096,
) -> np.ndarray:
    """HSC-climb a posterior after conditioning on each row's held subtree."""

    post = np.asarray(posterior, dtype=np.float32)
    held = np.asarray(held, dtype=np.int64)
    if post.ndim != 2 or held.shape != (len(post),):
        raise ValueError("posterior/held shapes are incompatible")
    if not 0.0 < float(theta) < 1.0:
        raise ValueError("theta must lie strictly between zero and one")
    desc = geo["desc"]
    anc = geo["anc"]
    depth = geo["depth"]
    result = np.empty(len(post), dtype=np.int32)
    for start in range(0, len(post), batch_size):
        stop = min(start + batch_size, len(post))
        h = held[start:stop]
        mask = desc[h]
        restricted = post[start:stop] * mask
        mass = restricted.sum(axis=1, keepdims=True)
        if np.any(mass <= 0):
            raise AssertionError("held subtree has zero posterior mass")
        restricted /= mass
        predicted = restricted.argmax(axis=1)
        node_mass = restricted @ desc.T.astype(np.float32)
        on_predicted_path = desc[:, predicted].T
        inside_held = anc[h]
        eligible = (node_mass >= float(theta)) & on_predicted_path & inside_held
        eligible[np.arange(stop - start), h] = True
        scores = np.where(eligible, depth[None, :], -1)
        result[start:stop] = scores.argmax(axis=1).astype(np.int32)
    return result


def _nodes_to_true_positions(nodes: np.ndarray, paths: np.ndarray) -> np.ndarray:
    matches = paths == np.asarray(nodes, dtype=np.int32)[:, None]
    valid = matches.any(axis=1)
    position = matches.argmax(axis=1).astype(np.int16)
    position[~valid] = -1
    return position


def prepare_candidate_tables(
    history: np.ndarray,
    current: np.ndarray,
    labels: np.ndarray,
    hierarchy: Any,
    theta: float,
    *,
    alphas: np.ndarray = ALPHA_GRID,
    batch_size: int = 4096,
) -> tuple[dict[str, np.ndarray], CandidateTables]:
    """Construct global and held-subtree HSC actions for the frozen alpha grid."""

    h = np.asarray(history, dtype=np.float32)
    c = np.asarray(current, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    a = np.asarray(alphas, dtype=np.float64)
    if h.shape != c.shape or h.ndim != 3 or h.shape[0] != len(y):
        raise ValueError("expected paired history/current [N,T,C] and labels [N]")
    if not np.all(np.diff(a) < 0) or a[0] != 1.0 or a[-1] != 0.0:
        raise ValueError("alphas must strictly decrease from 1 to 0")
    geo = build_geometry(hierarchy)
    paths, path_info, lengths = true_path_table(y, geo)
    k_count, n, cutoffs, depth_count = len(a), h.shape[0], h.shape[1], paths.shape[1]
    global_nodes = np.empty((k_count, n, cutoffs), dtype=np.int32)
    global_positions = np.full((k_count, n, cutoffs), -1, dtype=np.int16)
    branch_nodes = np.full((k_count, n, cutoffs, depth_count), -1, dtype=np.int32)
    branch_positions = np.full((k_count, n, cutoffs, depth_count), -1, dtype=np.int16)
    root = np.zeros(n, dtype=np.int32)
    for alpha_index, alpha in enumerate(a):
        for cutoff in range(cutoffs):
            mixed = geometric_prior_attenuation(h[:, cutoff], c[:, cutoff], float(alpha))
            nodes = _hsc_within_held(mixed, root, theta, geo, batch_size=batch_size)
            global_nodes[alpha_index, :, cutoff] = nodes
            global_positions[alpha_index, :, cutoff] = _nodes_to_true_positions(nodes, paths)
            for path_position in range(depth_count):
                valid = path_position < lengths
                if not valid.any():
                    continue
                held = np.where(valid, paths[:, path_position], 0)
                local_nodes = _hsc_within_held(
                    mixed, held, theta, geo, batch_size=batch_size
                )
                branch_nodes[alpha_index, :, cutoff, path_position] = local_nodes
                positions = _nodes_to_true_positions(local_nodes, paths)
                positions[~valid] = -1
                branch_positions[alpha_index, :, cutoff, path_position] = positions
    return geo, CandidateTables(
        alphas=a,
        path_nodes=paths,
        path_information=path_info,
        path_lengths=lengths,
        global_nodes=global_nodes,
        global_positions=global_positions,
        branch_nodes=branch_nodes,
        branch_positions=branch_positions,
    )


def _aucst_weights(cutoffs: int) -> np.ndarray:
    x = np.asarray(MONTH_ENDS[:cutoffs], dtype=np.float64)
    if len(x) != cutoffs or cutoffs < 1:
        raise ValueError("unsupported number of cutoffs")
    weights = np.zeros(cutoffs, dtype=np.float64)
    if cutoffs == 1:
        weights[0] = 0.5 * x[0]
        return weights
    weights[0] = 0.5 * x[0] + 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    for cutoff in range(1, cutoffs - 1):
        weights[cutoff] = 0.5 * (x[cutoff] - x[cutoff - 1])
        weights[cutoff] += 0.5 * (x[cutoff + 1] - x[cutoff])
    return weights


def _solve_family(
    tables: CandidateTables,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
    family: str,
) -> OracleResult:
    """Solve one label-aware action family exactly by backward dynamic programming."""

    if family not in {"history_defer", "global_attenuation", "branch_local_attenuation"}:
        raise ValueError(f"unknown oracle family: {family}")
    n, cutoffs = tables.global_positions.shape[1:]
    depth_count = tables.path_nodes.shape[1]
    if family == "history_defer":
        action_positions = tables.global_positions[:1, :, :, None]
        action_positions = np.broadcast_to(
            action_positions, (1, n, cutoffs, depth_count)
        )
        alpha_indices = np.asarray([0], dtype=np.int8)
        local_actions = np.asarray([False])
        cap_count = 1
        reset_on_descent = False
    elif family == "global_attenuation":
        action_positions = tables.global_positions[:, :, :, None]
        action_positions = np.broadcast_to(
            action_positions, (*tables.global_positions.shape, depth_count)
        )
        alpha_indices = np.arange(len(tables.alphas), dtype=np.int8)
        local_actions = np.zeros(len(tables.alphas), dtype=bool)
        cap_count = len(tables.alphas)
        reset_on_descent = False
    else:
        global_actions = np.broadcast_to(
            tables.global_positions[:, :, :, None],
            (*tables.global_positions.shape, depth_count),
        )
        action_positions = np.concatenate([global_actions, tables.branch_positions], axis=0)
        alpha_indices = np.concatenate([
            np.arange(len(tables.alphas), dtype=np.int8),
            np.arange(len(tables.alphas), dtype=np.int8),
        ])
        local_actions = np.concatenate([
            np.zeros(len(tables.alphas), dtype=bool),
            np.ones(len(tables.alphas), dtype=bool),
        ])
        cap_count = len(tables.alphas)
        reset_on_descent = True

    weights = _aucst_weights(cutoffs)
    path_info = tables.path_information
    valid_state = np.arange(depth_count)[None, :] < tables.path_lengths[:, None]
    next_value = np.full((n, depth_count, cap_count), -np.inf, dtype=np.float64)
    next_value[valid_state, :] = 0.0
    choices = np.full((cutoffs, n, depth_count, cap_count), -1, dtype=np.int8)
    row_index = np.arange(n)
    tolerance = 1e-12
    for cutoff in range(cutoffs - 1, -1, -1):
        value = np.full_like(next_value, -np.inf)
        for position in range(depth_count):
            state_valid = valid_state[:, position]
            if not state_valid.any():
                continue
            immediate_defer = weights[cutoff] * path_info[:, position]
            for cap in range(cap_count):
                best = immediate_defer + next_value[:, position, cap]
                best[~state_valid] = -np.inf
                best_action = np.full(n, -1, dtype=np.int8)
                for action in range(len(action_positions)):
                    alpha_index = int(alpha_indices[action])
                    if cap_count > 1 and alpha_index < cap:
                        continue
                    proposal = np.asarray(
                        action_positions[action, :, cutoff, position], dtype=np.int64
                    )
                    legal = state_valid & (proposal > position)
                    clipped = np.clip(proposal, 0, depth_count - 1)
                    new_cap = 0 if reset_on_descent else min(alpha_index, cap_count - 1)
                    candidate = weights[cutoff] * path_info[row_index, clipped]
                    candidate += next_value[row_index, clipped, new_cap]
                    improve = legal & (candidate > best + tolerance)
                    best[improve] = candidate[improve]
                    best_action[improve] = action
                value[:, position, cap] = best
                choices[cutoff, :, position, cap] = best_action
        next_value = value

    positions = np.zeros(n, dtype=np.int16)
    caps = np.zeros(n, dtype=np.int8)
    trajectory = np.empty((n, cutoffs), dtype=np.int32)
    chosen_actions = np.full((n, cutoffs), -1, dtype=np.int8)
    chosen_alpha = np.full((n, cutoffs), -1, dtype=np.int8)
    chosen_local = np.zeros((n, cutoffs), dtype=bool)
    for cutoff in range(cutoffs):
        action = choices[cutoff, row_index, positions, caps]
        acted = action >= 0
        if acted.any():
            proposed = action_positions[
                np.maximum(action, 0), row_index, cutoff, positions
            ].astype(np.int16)
            positions[acted] = proposed[acted]
            selected_alpha = alpha_indices[np.maximum(action, 0)]
            chosen_alpha[acted, cutoff] = selected_alpha[acted]
            chosen_local[acted, cutoff] = local_actions[np.maximum(action, 0)][acted]
            if cap_count > 1:
                if reset_on_descent:
                    caps[acted] = 0
                else:
                    caps[acted] = selected_alpha[acted]
        chosen_actions[:, cutoff] = action
        trajectory[:, cutoff] = tables.path_nodes[row_index, positions]

    if np.any(~geo["desc"][trajectory, np.asarray(labels)[:, None]]):
        raise AssertionError("label-aware oracle left the true path")
    if np.any(np.diff(geo["depth"][trajectory], axis=1) < 0):
        raise AssertionError("label-aware oracle trajectory is not irreversible")
    acted = chosen_actions >= 0
    attenuated = acted & (chosen_alpha > 0)
    summary = {
        "n_parcel_years": int(n),
        "accepted_action_rate_per_cutoff": float(acted.mean()),
        "defer_rate_per_cutoff": float((~acted).mean()),
        "parcel_year_attenuation_rate": float(attenuated.any(axis=1).mean()),
        "accepted_attenuation_rate_per_cutoff": float(attenuated.mean()),
        "parcel_year_branch_local_rate": float(chosen_local.any(axis=1).mean()),
        "accepted_branch_local_rate_per_cutoff": float(chosen_local.mean()),
        "accepted_alpha_counts": {
            f"{alpha:.2f}": int((chosen_alpha == index).sum())
            for index, alpha in enumerate(tables.alphas)
        },
    }
    return OracleResult(
        family=family,
        trajectory=trajectory,
        action_index=chosen_actions,
        alpha_index=chosen_alpha,
        used_branch_local=chosen_local,
        metrics_per_parcel=trajectory_metrics_per_parcel(
            trajectory, np.asarray(labels, dtype=np.int64), geo
        ),
        action_summary=summary,
    )


def solve_rich_action_oracles(
    history: np.ndarray,
    current: np.ndarray,
    labels: np.ndarray,
    hierarchy: Any,
    theta: float,
    *,
    alphas: np.ndarray = ALPHA_GRID,
    batch_size: int = 4096,
) -> dict[str, OracleResult | dict[str, np.ndarray] | CandidateTables]:
    """Build and solve the three nested oracle families plus frozen reference."""

    geo, tables = prepare_candidate_tables(
        history, current, labels, hierarchy, theta,
        alphas=alphas, batch_size=batch_size,
    )
    reference_traj = _monotone_project(tables.global_nodes[0], geo)
    reference = {
        "trajectory": reference_traj,
        "metrics_per_parcel": trajectory_metrics_per_parcel(
            reference_traj, np.asarray(labels, dtype=np.int64), geo
        ),
    }
    results: dict[str, OracleResult | dict[str, np.ndarray] | CandidateTables] = {
        "history_fixed": reference,
        "candidate_tables": tables,
    }
    for family in (
        "history_defer", "global_attenuation", "branch_local_attenuation"
    ):
        results[family] = _solve_family(tables, labels, geo, family)
    values = []
    for family in (
        "history_defer", "global_attenuation", "branch_local_attenuation"
    ):
        result = results[family]
        assert isinstance(result, OracleResult)
        values.append(float(result.metrics_per_parcel["aucst"].mean()))
    if np.any(np.diff(values) < -1e-10):
        raise AssertionError(f"nested oracle values are not monotone: {values}")
    return results
