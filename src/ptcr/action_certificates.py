"""Label-free certificates for counterfactual hierarchical actions.

The certificate is dataset agnostic.  A prior-attenuated proposal is eligible
only when the history and current endpoints enter the same immediate child of
the held state for a frozen number of consecutive cutoffs.  Exact history
descent and implicit hold remain available, so certification can always fall
back to the reference trajectory.
"""
from __future__ import annotations

import numpy as np

from .rich_action_oracle import CandidateTables


def immediate_child(
    held: np.ndarray,
    candidate: np.ndarray,
    geo: dict[str, np.ndarray],
    parent: np.ndarray,
) -> np.ndarray:
    held = np.asarray(held, dtype=np.int64)
    cursor = np.asarray(candidate, dtype=np.int64).copy()
    output = np.full(len(held), -1, dtype=np.int32)
    valid_candidate = cursor >= 0
    active = valid_candidate.copy()
    rows = np.flatnonzero(valid_candidate)
    active[rows] &= geo["anc"][held[rows], cursor[rows]]
    active[rows] &= geo["depth"][cursor[rows]] > geo["depth"][held[rows]]
    for _ in range(len(parent)):
        if not active.any():
            break
        indices = np.flatnonzero(active)
        ancestors = parent[cursor[indices]]
        done = ancestors == held[indices]
        if done.any():
            output[indices[done]] = cursor[indices[done]]
            active[indices[done]] = False
        remaining = indices[~done]
        cursor[remaining] = ancestors[~done]
        active[remaining] &= cursor[remaining] >= 0
    return output


def consensus_mask(
    tables: CandidateTables,
    geo: dict[str, np.ndarray],
    parent: np.ndarray,
    persistence: int,
) -> np.ndarray:
    """Return the causal endpoint-consensus certificate for every action."""

    if persistence < 1:
        raise ValueError("persistence must be positive")
    n, cutoffs, depths = (
        tables.global_nodes.shape[1],
        tables.global_nodes.shape[2],
        tables.path_nodes.shape[1],
    )
    k_count = len(tables.alphas)
    allowed = np.zeros((n, cutoffs, depths, 2 * k_count), dtype=bool)
    allowed[..., 0] = True  # exact alpha=1 history residual
    common_children = np.full((n, cutoffs, depths), -1, dtype=np.int32)
    for position in range(depths):
        valid = position < tables.path_lengths
        held = np.where(valid, tables.path_nodes[:, position], 0)
        for cutoff in range(cutoffs):
            history_node = tables.branch_nodes[0, :, cutoff, position]
            current_node = tables.branch_nodes[-1, :, cutoff, position]
            history_child = immediate_child(held, history_node, geo, parent)
            current_child = immediate_child(held, current_node, geo, parent)
            common_children[:, cutoff, position] = np.where(
                valid & (history_child >= 0) & (history_child == current_child),
                history_child,
                -1,
            )
    for position in range(depths):
        for cutoff in range(cutoffs):
            common = common_children[:, cutoff, position]
            if cutoff + 1 < persistence:
                common = np.full_like(common, -1)
            else:
                for lag in range(1, persistence):
                    common = np.where(
                        common == common_children[:, cutoff - lag, position], common, -1
                    )
            valid_common = common >= 0
            for action in range(1, 2 * k_count):
                alpha = action % k_count
                candidate = (
                    tables.branch_nodes[alpha, :, cutoff, position]
                    if action >= k_count
                    else tables.global_nodes[alpha, :, cutoff]
                )
                permitted = np.zeros(n, dtype=bool)
                rows = np.flatnonzero(valid_common)
                permitted[rows] = geo["anc"][common[rows], candidate[rows]]
                allowed[:, cutoff, position, action] = permitted
    return allowed


def apply_certificate(
    scores: np.ndarray, values: np.ndarray, allowed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mask uncertified candidates without changing any certified score."""

    certified_scores = np.asarray(scores, dtype=np.float32).copy()
    certified_values = np.asarray(values, dtype=np.float32).copy()
    certified_scores[~allowed] = np.inf
    certified_values[~allowed] = np.nan
    return certified_scores, certified_values
