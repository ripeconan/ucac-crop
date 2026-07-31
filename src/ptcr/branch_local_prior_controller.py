"""Learned candidate-risk controller for branch-local prior attenuation.

The controller predicts whether a concrete legal tree action is unsafe.  It
does not imitate a rare prior-harm label or use a target label as an input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from sklearn.isotonic import IsotonicRegression

from .actionability_probe import (
    _monotone_project,
    _monotone_step,
    build_geometry,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from .rich_action_oracle import (
    ALPHA_GRID,
    CandidateTables,
    OracleResult,
    _aucst_weights,
    geometric_prior_attenuation,
)


RISK_THRESHOLDS = np.asarray(
    [-1.0, 0.001, 0.002, 0.005, 0.010, 0.020, 0.030,
     0.050, 0.075, 0.100, 0.150, 0.200, 0.300, 0.500,
     0.600, 0.700, 0.800, 0.850, 0.900, 0.925, 0.950,
     0.975, 0.990, 0.995, 0.999],
    dtype=np.float64,
)

FEATURE_NAMES = (
    "cutoff_fraction",
    "alpha",
    "is_branch_local",
    "held_information",
    "candidate_information",
    "information_gain",
    "held_depth_fraction",
    "candidate_depth_fraction",
    "history_held_mass",
    "current_held_mass",
    "history_candidate_conditional_mass",
    "current_candidate_conditional_mass",
    "mixed_candidate_conditional_mass",
    "history_top1_conditional",
    "history_top2_margin_conditional",
    "current_top1_conditional",
    "current_top2_margin_conditional",
    "mixed_top1_conditional",
    "mixed_top2_margin_conditional",
    "history_entropy_conditional",
    "current_entropy_conditional",
    "history_current_js_conditional",
    "candidate_log_current_history_ratio",
    "root_js_current",
    "root_js_cumulative_mean",
    "root_conflict_cumulative_fraction",
)


@dataclass(frozen=True)
class RiskTrainingRows:
    features: np.ndarray
    unsafe: np.ndarray
    advantage: np.ndarray
    folds: np.ndarray
    sample_indices: np.ndarray
    cutoffs: np.ndarray
    held_positions: np.ndarray
    summary: dict[str, Any]


@dataclass(frozen=True)
class RiskModelState:
    model: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    summary: dict[str, Any]


@dataclass(frozen=True)
class RiskCalibrator:
    x_thresholds: np.ndarray
    y_thresholds: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        scores = np.asarray(values, dtype=np.float32)
        return np.interp(
            scores, self.x_thresholds, self.y_thresholds,
            left=float(self.y_thresholds[0]), right=float(self.y_thresholds[-1]),
        ).astype(np.float32)


def load_evidence_model(path: str | Path, device: torch.device) -> RiskModelState:
    """Reconstruct a frozen recurrent risk/value model for audit-only scoring."""

    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if tuple(checkpoint["feature_names"]) != tuple(FEATURE_NAMES):
        raise ValueError("saved model feature contract drifted")
    summary = dict(checkpoint["metadata"]["model_summary"])
    model = EvidenceStateRiskGRU(
        len(FEATURE_NAMES), len(EVIDENCE_FEATURE_NAMES)
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.sequence_mean = torch.tensor(summary["sequence_mean"], device=device)  # type: ignore[attr-defined]
    model.sequence_scale = torch.tensor(summary["sequence_scale"], device=device)  # type: ignore[attr-defined]
    model.advantage_mean = torch.tensor(summary["advantage_mean"], device=device)  # type: ignore[attr-defined]
    model.advantage_scale = torch.tensor(summary["advantage_scale"], device=device)  # type: ignore[attr-defined]
    return RiskModelState(
        model=model.eval(),
        mean=checkpoint["mean"].detach().cpu().numpy().astype(np.float32),
        scale=checkpoint["scale"].detach().cpu().numpy().astype(np.float32),
        summary=summary,
    )


def fit_isotonic_calibrator(scores: np.ndarray, unsafe: np.ndarray) -> RiskCalibrator:
    values = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(unsafe, dtype=np.float64)
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(values, targets)
    return RiskCalibrator(
        x_thresholds=np.asarray(model.X_thresholds_, dtype=np.float32),
        y_thresholds=np.asarray(model.y_thresholds_, dtype=np.float32),
    )


def calibrate_finite_scores(scores: np.ndarray, calibrator: RiskCalibrator) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32).copy()
    finite = np.isfinite(values)
    values[finite] = calibrator.transform(values[finite])
    return values


class ActionRiskMLP(nn.Module):
    def __init__(self, features: int, width: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(features, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


EVIDENCE_FEATURE_NAMES = (
    "history_entropy",
    "current_entropy",
    "history_top1",
    "current_top1",
    "history_margin",
    "current_margin",
    "history_current_js",
    "history_current_l1",
    "argmax_conflict",
    "max_current_history_log_ratio",
    "js_first_difference",
    "l1_first_difference",
)


class EvidenceStateRiskGRU(nn.Module):
    """Small causal evidence state with safety and action-value heads.

    The risk head estimates whether a candidate leaves the true path.  The
    value head distils the label-aware dynamic programme's remaining-season
    advantage on selection data.  Keeping both heads on one state encoder is
    deliberately smaller than training a separate expert per action family.
    """

    def __init__(self, action_features: int, evidence_features: int, hidden: int = 24):
        super().__init__()
        self.evidence_gru = nn.GRU(evidence_features, hidden, batch_first=True)
        self.risk_head = nn.Sequential(
            nn.Linear(action_features + hidden, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(action_features + hidden, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def encode_sequence(self, sequence: torch.Tensor) -> torch.Tensor:
        values, _ = self.evidence_gru(sequence)
        return values

    def forward_rows(
        self,
        action_features: torch.Tensor,
        sequences: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            sequences, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.evidence_gru(packed)
        joined = torch.cat([action_features, hidden[-1]], dim=1)
        return self.risk_head(joined).squeeze(-1)

    def forward_rows_both(
        self,
        action_features: torch.Tensor,
        sequences: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed = nn.utils.rnn.pack_padded_sequence(
            sequences, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.evidence_gru(packed)
        joined = torch.cat([action_features, hidden[-1]], dim=1)
        return (
            self.risk_head(joined).squeeze(-1),
            self.value_head(joined).squeeze(-1),
        )

    def score_hidden(
        self, action_features: torch.Tensor, evidence_hidden: torch.Tensor
    ) -> torch.Tensor:
        return self.risk_head(torch.cat([action_features, evidence_hidden], dim=1)).squeeze(-1)

    def score_hidden_both(
        self, action_features: torch.Tensor, evidence_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joined = torch.cat([action_features, evidence_hidden], dim=1)
        return self.risk_head(joined).squeeze(-1), self.value_head(joined).squeeze(-1)


def group_folds(groups: np.ndarray, n_folds: int = 5) -> np.ndarray:
    values = np.asarray(groups).astype(str)
    unique = np.unique(values)
    if len(unique) < n_folds:
        raise ValueError(f"need at least {n_folds} groups, found {len(unique)}")
    # Deterministic multiplicative hashing without Python's randomized hash.
    order = sorted(unique.tolist(), key=lambda value: __import__("hashlib").sha256(
        value.encode("utf-8")
    ).hexdigest())
    mapping = {value: index % n_folds for index, value in enumerate(order)}
    return np.asarray([mapping[value] for value in values], dtype=np.int8)


def temporal_context(history: np.ndarray, current: np.ndarray) -> np.ndarray:
    h = np.asarray(history, dtype=np.float64)
    c = np.asarray(current, dtype=np.float64)
    middle = 0.5 * (h + c)
    js = 0.5 * np.sum(
        h * (np.log(np.clip(h, 1e-30, 1.0)) - np.log(np.clip(middle, 1e-30, 1.0))),
        axis=-1,
    )
    js += 0.5 * np.sum(
        c * (np.log(np.clip(c, 1e-30, 1.0)) - np.log(np.clip(middle, 1e-30, 1.0))),
        axis=-1,
    )
    conflict = (h.argmax(axis=-1) != c.argmax(axis=-1)).astype(np.float64)
    divisor = np.arange(1, h.shape[1] + 1, dtype=np.float64)[None, :]
    cumulative_js = np.cumsum(js, axis=1) / divisor
    cumulative_conflict = np.cumsum(conflict, axis=1) / divisor
    return np.stack([js, cumulative_js, cumulative_conflict], axis=-1).astype(np.float32)


def evidence_sequence(history: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Label-free per-cutoff evidence inputs for the branch-reset state model."""

    h = np.asarray(history, dtype=np.float64)
    c = np.asarray(current, dtype=np.float64)
    h_entropy = -np.sum(h * np.log(np.clip(h, 1e-30, 1.0)), axis=-1)
    c_entropy = -np.sum(c * np.log(np.clip(c, 1e-30, 1.0)), axis=-1)
    h_sorted = np.partition(h, -2, axis=-1)[..., -2:]
    c_sorted = np.partition(c, -2, axis=-1)[..., -2:]
    h_sorted.sort(axis=-1)
    c_sorted.sort(axis=-1)
    middle = 0.5 * (h + c)
    js = 0.5 * np.sum(
        h * (np.log(np.clip(h, 1e-30, 1.0)) - np.log(np.clip(middle, 1e-30, 1.0))),
        axis=-1,
    )
    js += 0.5 * np.sum(
        c * (np.log(np.clip(c, 1e-30, 1.0)) - np.log(np.clip(middle, 1e-30, 1.0))),
        axis=-1,
    )
    l1 = np.abs(h - c).sum(axis=-1)
    conflict = (h.argmax(axis=-1) != c.argmax(axis=-1)).astype(np.float64)
    log_ratio = np.log(np.clip(c, 1e-12, 1.0)) - np.log(np.clip(h, 1e-12, 1.0))
    js_delta = np.diff(js, axis=1, prepend=np.zeros((len(js), 1)))
    l1_delta = np.diff(l1, axis=1, prepend=np.zeros((len(l1), 1)))
    values = np.stack([
        h_entropy, c_entropy,
        h_sorted[..., 1], c_sorted[..., 1],
        h_sorted[..., 1] - h_sorted[..., 0],
        c_sorted[..., 1] - c_sorted[..., 0],
        js, l1, conflict, log_ratio.max(axis=-1), js_delta, l1_delta,
    ], axis=-1).astype(np.float32)
    if values.shape[-1] != len(EVIDENCE_FEATURE_NAMES) or not np.isfinite(values).all():
        raise AssertionError("invalid causal evidence sequence")
    return values


def branch_conditioned_evidence_sequences(
    history: np.ndarray,
    current: np.ndarray,
    tables: CandidateTables,
    geo: dict[str, np.ndarray],
) -> np.ndarray:
    """Causal two-stream evidence sequence conditioned on each true branch.

    Output is ``[N,D,T,E]``.  Switching the held state therefore switches the
    recurrent evidence stream to the matching subtree, while the shared GRU
    parameters remain common across all branches and datasets.
    """

    h = np.asarray(history, dtype=np.float32)
    c = np.asarray(current, dtype=np.float32)
    n, cutoffs, classes = h.shape
    depths = tables.path_nodes.shape[1]
    output = np.zeros(
        (n, depths, cutoffs, len(EVIDENCE_FEATURE_NAMES)), dtype=np.float32
    )
    row = np.arange(n)
    for position in range(depths):
        valid = position < tables.path_lengths
        if not valid.any():
            continue
        selected = row[valid]
        nodes = tables.path_nodes[selected, position]
        mask = geo["desc"][nodes].astype(np.float32)
        h_branch = h[selected] * mask[:, None, :]
        c_branch = c[selected] * mask[:, None, :]
        h_mass = h_branch.sum(axis=-1, keepdims=True)
        c_mass = c_branch.sum(axis=-1, keepdims=True)
        if np.any(h_mass <= 0) or np.any(c_mass <= 0):
            raise AssertionError("branch posterior has zero mass")
        h_branch /= h_mass
        c_branch /= c_mass
        output[selected, position] = evidence_sequence(h_branch, c_branch)
    if not np.isfinite(output).all() or output.shape[-1] != len(EVIDENCE_FEATURE_NAMES):
        raise AssertionError("invalid branch-conditioned evidence tensor")
    return output


def _top_margin(posterior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if posterior.shape[1] == 1:
        return posterior[:, 0], posterior[:, 0]
    top = np.partition(posterior, -2, axis=1)[:, -2:]
    top.sort(axis=1)
    return top[:, 1], top[:, 1] - top[:, 0]


def candidate_features(
    history_t: np.ndarray,
    current_t: np.ndarray,
    held: np.ndarray,
    candidate: np.ndarray,
    alpha: np.ndarray,
    is_local: np.ndarray,
    cutoff: np.ndarray,
    context_t: np.ndarray,
    geo: dict[str, np.ndarray],
) -> np.ndarray:
    """Causal, label-free features for concrete candidate actions."""

    h = np.asarray(history_t, dtype=np.float64)
    c = np.asarray(current_t, dtype=np.float64)
    held = np.asarray(held, dtype=np.int64)
    candidate = np.asarray(candidate, dtype=np.int64)
    alpha = np.asarray(alpha, dtype=np.float64)
    local = np.asarray(is_local, dtype=np.float64)
    cutoff = np.asarray(cutoff, dtype=np.float64)
    if h.shape != c.shape or h.ndim != 2:
        raise ValueError("posterior action rows must be paired [R,C]")
    rows = len(h)
    for values in (held, candidate, alpha, local, cutoff):
        if values.shape != (rows,):
            raise ValueError("candidate feature row shapes differ")
    desc = geo["desc"]
    held_mask = desc[held]
    candidate_mask = desc[candidate]
    h_held_mass = np.sum(h * held_mask, axis=1)
    c_held_mass = np.sum(c * held_mask, axis=1)
    h_cond = h * held_mask / np.clip(h_held_mass[:, None], 1e-30, None)
    c_cond = c * held_mask / np.clip(c_held_mass[:, None], 1e-30, None)
    # Row-specific alpha geometric interpolation.
    log_mix = alpha[:, None] * np.log(np.clip(h_cond, 1e-30, 1.0))
    log_mix += (1.0 - alpha[:, None]) * np.log(np.clip(c_cond, 1e-30, 1.0))
    log_mix -= log_mix.max(axis=1, keepdims=True)
    mix = np.exp(log_mix) * held_mask
    mix /= np.clip(mix.sum(axis=1, keepdims=True), 1e-30, None)
    h_candidate = np.sum(h_cond * candidate_mask, axis=1)
    c_candidate = np.sum(c_cond * candidate_mask, axis=1)
    m_candidate = np.sum(mix * candidate_mask, axis=1)
    h_top, h_margin = _top_margin(h_cond)
    c_top, c_margin = _top_margin(c_cond)
    m_top, m_margin = _top_margin(mix)
    h_entropy = -np.sum(h_cond * np.log(np.clip(h_cond, 1e-30, 1.0)), axis=1)
    c_entropy = -np.sum(c_cond * np.log(np.clip(c_cond, 1e-30, 1.0)), axis=1)
    middle = 0.5 * (h_cond + c_cond)
    js = 0.5 * np.sum(
        h_cond * (np.log(np.clip(h_cond, 1e-30, 1.0))
                  - np.log(np.clip(middle, 1e-30, 1.0))), axis=1
    )
    js += 0.5 * np.sum(
        c_cond * (np.log(np.clip(c_cond, 1e-30, 1.0))
                  - np.log(np.clip(middle, 1e-30, 1.0))), axis=1
    )
    info = geo["info"]
    depth = geo["depth"].astype(np.float64)
    maximum_depth = max(1.0, float(depth.max()))
    values = np.column_stack([
        cutoff / 11.0,
        alpha,
        local,
        info[held],
        info[candidate],
        info[candidate] - info[held],
        depth[held] / maximum_depth,
        depth[candidate] / maximum_depth,
        h_held_mass,
        c_held_mass,
        h_candidate,
        c_candidate,
        m_candidate,
        h_top,
        h_margin,
        c_top,
        c_margin,
        m_top,
        m_margin,
        h_entropy,
        c_entropy,
        js,
        np.log(np.clip(c_candidate, 1e-12, 1.0))
        - np.log(np.clip(h_candidate, 1e-12, 1.0)),
        np.asarray(context_t)[:, 0],
        np.asarray(context_t)[:, 1],
        np.asarray(context_t)[:, 2],
    ]).astype(np.float32)
    if values.shape != (rows, len(FEATURE_NAMES)) or not np.isfinite(values).all():
        raise AssertionError("invalid candidate feature matrix")
    return values


def _held_before_from_oracle(
    oracle: OracleResult,
    tables: CandidateTables,
) -> tuple[np.ndarray, np.ndarray]:
    n, cutoffs = oracle.trajectory.shape
    held = np.concatenate([
        np.zeros((n, 1), dtype=np.int32), oracle.trajectory[:, :-1]
    ], axis=1)
    positions = np.full((n, cutoffs), -1, dtype=np.int16)
    for cutoff in range(cutoffs):
        matches = tables.path_nodes == held[:, cutoff, None]
        if not matches.any(axis=1).all():
            raise AssertionError("oracle held state is not on its true path")
        positions[:, cutoff] = matches.argmax(axis=1).astype(np.int16)
    return held, positions


def branch_local_action_advantages(tables: CandidateTables) -> np.ndarray:
    """Exact remaining-season advantage for every safe branch-local action.

    The target is computed only from selection labels through their true-path
    candidate positions.  It is unavailable (NaN) for an off-path action and
    therefore never leaks into the safety target.  A safe action may still
    have negative advantage because acting now can lose a better future
    option; retaining those targets is precisely why safety and value require
    separate heads.  Values are normalized to AUCST units, making the learned
    score comparable across cutoff grids.
    """

    n, cutoffs = tables.global_positions.shape[1:]
    depth_count = tables.path_nodes.shape[1]
    k_count = len(tables.alphas)
    global_positions = np.broadcast_to(
        tables.global_positions[:, :, :, None],
        (k_count, n, cutoffs, depth_count),
    )
    action_positions = np.concatenate(
        [global_positions, tables.branch_positions], axis=0
    )
    valid_state = (
        np.arange(depth_count)[None, :] < tables.path_lengths[:, None]
    )
    weights = _aucst_weights(cutoffs)
    normalizer = float(weights.sum())
    next_value = np.full((n, depth_count), -np.inf, dtype=np.float64)
    next_value[valid_state] = 0.0
    advantages = np.full(
        (n, cutoffs, depth_count, 2 * k_count), np.nan, dtype=np.float32
    )
    row = np.arange(n)
    for cutoff in range(cutoffs - 1, -1, -1):
        value = np.full_like(next_value, -np.inf)
        for position in range(depth_count):
            state_valid = valid_state[:, position]
            if not state_valid.any():
                continue
            defer = (
                weights[cutoff] * tables.path_information[:, position]
                + next_value[:, position]
            )
            best = defer.copy()
            best[~state_valid] = -np.inf
            for action in range(2 * k_count):
                proposal = action_positions[action, :, cutoff, position]
                legal = state_valid & (proposal > position)
                clipped = np.clip(proposal, 0, depth_count - 1)
                q_value = (
                    weights[cutoff]
                    * tables.path_information[row, clipped]
                    + next_value[row, clipped]
                )
                advantages[legal, cutoff, position, action] = (
                    (q_value[legal] - defer[legal]) / normalizer
                ).astype(np.float32)
                best[legal] = np.maximum(best[legal], q_value[legal])
            value[:, position] = best
        next_value = value
    return advantages


def reachable_true_path_states(tables: CandidateTables) -> np.ndarray:
    """Return the exact causal closure of safe states under frozen actions."""

    n, cutoffs = tables.global_positions.shape[1:]
    depth_count = tables.path_nodes.shape[1]
    k_count = len(tables.alphas)
    reachable = np.zeros((n, cutoffs, depth_count), dtype=bool)
    reachable[:, 0, 0] = True
    rows = np.arange(n)
    for cutoff in range(cutoffs):
        after = reachable[:, cutoff].copy()  # defer is always available
        for position in range(depth_count):
            active = reachable[:, cutoff, position]
            if not active.any():
                continue
            for alpha_index in range(k_count):
                for proposal in (
                    tables.global_positions[alpha_index, :, cutoff],
                    tables.branch_positions[alpha_index, :, cutoff, position],
                ):
                    legal = active & (proposal > position)
                    selected = rows[legal]
                    after[selected, proposal[legal]] = True
        if cutoff + 1 < cutoffs:
            reachable[:, cutoff + 1] = after
    return reachable


def build_risk_training_rows(
    history: np.ndarray,
    current: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    tables: CandidateTables,
    oracle: OracleResult,
    geo: dict[str, np.ndarray],
    *,
    state_coverage: str = "oracle_visited",
) -> RiskTrainingRows:
    """Create dense action-risk/value labels on frozen selection states.

    ``reachable_true_path`` is the one predeclared coverage repair for teacher-
    forcing shift: it covers root plus every correct node produced by any
    frozen candidate action, rather than only states selected by the oracle.
    This is a provable superset of safe deployment states without enumerating
    internal tree nodes that no controller action can ever publish.
    """

    if state_coverage not in {
        "oracle_visited", "reachable_true_path", "all_true_path"
    }:
        raise ValueError(f"unknown state coverage: {state_coverage}")

    h = np.asarray(history, dtype=np.float32)
    c = np.asarray(current, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    sample_folds = group_folds(groups)
    context = temporal_context(h, c)
    oracle_held, oracle_held_positions = _held_before_from_oracle(oracle, tables)
    oracle_advantage = branch_local_action_advantages(tables)
    reachable = reachable_true_path_states(tables)
    k_count = len(tables.alphas)
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    advantages: list[np.ndarray] = []
    folds: list[np.ndarray] = []
    sample_indices: list[np.ndarray] = []
    cutoff_indices: list[np.ndarray] = []
    held_position_indices: list[np.ndarray] = []
    legal_count = 0
    row = np.arange(len(y))
    for cutoff in range(h.shape[1]):
        if state_coverage == "oracle_visited":
            states = [(oracle_held_positions[:, cutoff], np.ones(len(y), dtype=bool))]
        else:
            states = [
                (
                    np.full(len(y), position, dtype=np.int16),
                    (position < tables.path_lengths)
                    & (
                        reachable[:, cutoff, position]
                        if state_coverage == "reachable_true_path"
                        else True
                    ),
                )
                for position in range(tables.path_nodes.shape[1])
            ]
        for position, state_valid in states:
            held = np.where(
                state_valid,
                tables.path_nodes[row, np.clip(position, 0, tables.path_nodes.shape[1] - 1)],
                0,
            )
            if state_coverage == "oracle_visited" and not np.array_equal(
                held, oracle_held[:, cutoff]
            ):
                raise AssertionError("oracle held-state reconstruction drifted")
            for action in range(2 * k_count):
                alpha_index = action % k_count
                local = action >= k_count
                if local:
                    candidate = tables.branch_nodes[
                        alpha_index, row, cutoff, position
                    ]
                else:
                    candidate = tables.global_nodes[alpha_index, :, cutoff]
                legal = state_valid & geo["anc"][held, candidate]
                legal &= geo["depth"][candidate] > geo["depth"][held]
                if not legal.any():
                    continue
                selected = np.flatnonzero(legal)
                legal_count += len(selected)
                features.append(candidate_features(
                    h[selected, cutoff], c[selected, cutoff],
                    held[selected], candidate[selected],
                    np.full(len(selected), tables.alphas[alpha_index]),
                    np.full(len(selected), local),
                    np.full(len(selected), cutoff), context[selected, cutoff], geo,
                ))
                targets.append(
                    (~geo["desc"][candidate[selected], y[selected]]).astype(np.float32)
                )
                advantages.append(
                    oracle_advantage[
                        selected, cutoff, position[selected], action
                    ].astype(np.float32)
                )
                folds.append(sample_folds[selected])
                sample_indices.append(selected.astype(np.int32))
                cutoff_indices.append(np.full(len(selected), cutoff, dtype=np.int8))
                held_position_indices.append(position[selected].astype(np.int16))
    if not features:
        raise RuntimeError("no legal candidate-action training rows")
    x = np.concatenate(features, axis=0)
    unsafe = np.concatenate(targets).astype(np.float32)
    advantage = np.concatenate(advantages).astype(np.float32)
    if not np.array_equal(np.isfinite(advantage), unsafe == 0):
        raise AssertionError("action advantage must exist exactly for safe candidates")
    fold = np.concatenate(folds).astype(np.int8)
    return RiskTrainingRows(
        features=x,
        unsafe=unsafe,
        advantage=advantage,
        folds=fold,
        sample_indices=np.concatenate(sample_indices).astype(np.int32),
        cutoffs=np.concatenate(cutoff_indices).astype(np.int8),
        held_positions=np.concatenate(held_position_indices).astype(np.int16),
        summary={
            "rows": int(len(x)),
            "unsafe_rows": int(unsafe.sum()),
            "unsafe_prevalence": float(unsafe.mean()),
            "safe_advantage_mean": float(np.nanmean(advantage)),
            "safe_advantage_positive_rate": float(
                np.mean(advantage[np.isfinite(advantage)] > 1e-8)
            ),
            "legal_rows": int(legal_count),
            "state_coverage": state_coverage,
            "fold_counts": {
                str(index): int((fold == index).sum()) for index in range(5)
            },
        },
    )


def fit_risk_model(
    features: np.ndarray,
    unsafe: np.ndarray,
    device: torch.device,
    *,
    epochs: int = 4,
    batch_size: int = 8192,
    seed: int = 20260730,
) -> RiskModelState:
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(unsafe, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or y.shape != (len(x),):
        raise ValueError("risk training shapes are invalid")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ActionRiskMLP(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    positives = float(y.sum())
    negatives = float(len(y) - positives)
    if positives == 0 or negatives == 0:
        raise RuntimeError("action-risk labels contain only one class")
    positive_weight = min(20.0, negatives / positives)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, device=device)
    )
    rng = np.random.default_rng(seed)
    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        total = 0.0
        count = 0
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            xb = torch.from_numpy((x[index] - mean) / scale).to(device)
            yb = torch.from_numpy(y[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        final_loss = total / max(1, count)
    return RiskModelState(
        model=model.eval(),
        mean=mean,
        scale=scale,
        summary={
            "epochs": epochs,
            "batch_size": batch_size,
            "width": 64,
            "optimizer": "AdamW(lr=0.002,weight_decay=0.0001)",
            "positive_weight": positive_weight,
            "final_train_loss": final_loss,
            "seed": seed,
        },
    )


def fit_evidence_risk_model(
    features: np.ndarray,
    unsafe: np.ndarray,
    sequences: np.ndarray,
    sample_indices: np.ndarray,
    cutoffs: np.ndarray,
    device: torch.device,
    *,
    advantage: np.ndarray | None = None,
    held_positions: np.ndarray | None = None,
    epochs: int = 4,
    batch_size: int = 8192,
    seed: int = 20260730,
) -> RiskModelState:
    """Fit the causal recurrent evidence state jointly with candidate risk."""

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(unsafe, dtype=np.float32)
    value_target = (
        None if advantage is None else np.asarray(advantage, dtype=np.float32)
    )
    seq = np.asarray(sequences, dtype=np.float32)
    sample = np.asarray(sample_indices, dtype=np.int64)
    cutoff = np.asarray(cutoffs, dtype=np.int64)
    held_position = (
        None if held_positions is None else np.asarray(held_positions, dtype=np.int64)
    )
    if x.shape != (len(y), len(FEATURE_NAMES)):
        raise ValueError("evidence-risk action feature shape mismatch")
    if sample.shape != y.shape or cutoff.shape != y.shape:
        raise ValueError("evidence-risk row references differ")
    if value_target is not None:
        if value_target.shape != y.shape:
            raise ValueError("action-value targets differ from risk rows")
        if not np.array_equal(np.isfinite(value_target), y == 0):
            raise ValueError("action value must be finite exactly on safe rows")
    if seq.ndim not in {3, 4} or seq.shape[-1] != len(EVIDENCE_FEATURE_NAMES):
        raise ValueError("evidence sequence shape mismatch")
    if seq.ndim == 4 and (
        held_position is None or held_position.shape != y.shape
    ):
        raise ValueError("branch evidence requires one held position per row")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    if seq.ndim == 4:
        assert held_position is not None
        pair_code = np.unique(sample * seq.shape[1] + held_position)
        normalization_sequences = seq[
            pair_code // seq.shape[1], pair_code % seq.shape[1]
        ]
    else:
        normalization_sequences = seq
    sequence_mean = normalization_sequences.mean(
        axis=(0, 1), dtype=np.float64
    ).astype(np.float32)
    sequence_scale = normalization_sequences.std(
        axis=(0, 1), dtype=np.float64
    ).astype(np.float32)
    sequence_scale[sequence_scale < 1e-6] = 1.0
    if value_target is None:
        advantage_mean = np.float32(0.0)
        advantage_scale = np.float32(1.0)
    else:
        safe_values = value_target[np.isfinite(value_target)]
        advantage_mean = np.float32(safe_values.mean(dtype=np.float64))
        advantage_scale = np.float32(safe_values.std(dtype=np.float64))
        if advantage_scale < 1e-6:
            advantage_scale = np.float32(1.0)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = EvidenceStateRiskGRU(
        len(FEATURE_NAMES), len(EVIDENCE_FEATURE_NAMES)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    positives = float(y.sum())
    negatives = float(len(y) - positives)
    if positives == 0 or negatives == 0:
        raise RuntimeError("evidence-risk labels contain only one class")
    positive_weight = min(20.0, negatives / positives)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, device=device)
    )
    value_loss_fn = nn.SmoothL1Loss()
    rng = np.random.default_rng(seed)
    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(x))
        total = 0.0
        count = 0
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            xb = torch.from_numpy((x[index] - mean) / scale).to(device)
            selected_sequence = (
                seq[sample[index], held_position[index]]
                if seq.ndim == 4 else seq[sample[index]]
            )
            sb = torch.from_numpy(
                (selected_sequence - sequence_mean) / sequence_scale
            ).to(device)
            lengths = torch.from_numpy((cutoff[index] + 1).astype(np.int64)).to(device)
            yb = torch.from_numpy(y[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            if value_target is None:
                loss = loss_fn(model.forward_rows(xb, sb, lengths), yb)
            else:
                risk_logits, value_logits = model.forward_rows_both(xb, sb, lengths)
                risk_loss = loss_fn(risk_logits, yb)
                valid_value = torch.isfinite(
                    torch.from_numpy(value_target[index]).to(device)
                )
                normalized_value = torch.from_numpy(
                    np.nan_to_num(
                        (value_target[index] - advantage_mean) / advantage_scale,
                        nan=0.0,
                    ).astype(np.float32)
                ).to(device)
                value_loss = value_loss_fn(
                    value_logits[valid_value], normalized_value[valid_value]
                )
                loss = risk_loss + value_loss
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        final_loss = total / max(1, count)
    summary = {
        "kind": (
            "branch_conditioned_evidence_gru_risk_value"
            if seq.ndim == 4 else "root_evidence_gru_risk_value"
        ),
        "epochs": epochs,
        "batch_size": batch_size,
        "evidence_hidden": 24,
        "risk_head_width": 64,
        "value_head_width": 64,
        "optimizer": "AdamW(lr=0.002,weight_decay=0.0001)",
        "positive_weight": positive_weight,
        "final_train_loss": final_loss,
        "seed": seed,
        "sequence_mean": sequence_mean.tolist(),
        "sequence_scale": sequence_scale.tolist(),
        "action_value_supervision": (
            "exact_selection_label_aware_dp_advantage"
            if value_target is not None else "disabled"
        ),
        "advantage_mean": float(advantage_mean),
        "advantage_scale": float(advantage_scale),
    }
    # Keep sequence normalization with the model state without expanding the
    # public dataclass surface used by the diagnostic MLP.
    model.sequence_mean = torch.from_numpy(sequence_mean).to(device)  # type: ignore[attr-defined]
    model.sequence_scale = torch.from_numpy(sequence_scale).to(device)  # type: ignore[attr-defined]
    model.advantage_mean = torch.tensor(advantage_mean, device=device)  # type: ignore[attr-defined]
    model.advantage_scale = torch.tensor(advantage_scale, device=device)  # type: ignore[attr-defined]
    return RiskModelState(model=model.eval(), mean=mean, scale=scale, summary=summary)


def predict_risk(
    state: RiskModelState,
    features: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 65536,
) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    result = np.empty(len(x), dtype=np.float32)
    state.model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            values = (x[start:stop] - state.mean) / state.scale
            logits = state.model(torch.from_numpy(values).to(device))
            result[start:stop] = torch.sigmoid(logits).cpu().numpy()
    return result


def predict_evidence_risk(
    state: RiskModelState,
    features: np.ndarray,
    sequences: np.ndarray,
    sample_indices: np.ndarray,
    cutoffs: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 32768,
) -> np.ndarray:
    if not isinstance(state.model, EvidenceStateRiskGRU):
        raise TypeError("state does not contain an evidence GRU")
    x = np.asarray(features, dtype=np.float32)
    seq = np.asarray(sequences, dtype=np.float32)
    sample = np.asarray(sample_indices, dtype=np.int64)
    cutoff = np.asarray(cutoffs, dtype=np.int64)
    result = np.empty(len(x), dtype=np.float32)
    seq_mean = state.model.sequence_mean.detach().cpu().numpy()  # type: ignore[attr-defined]
    seq_scale = state.model.sequence_scale.detach().cpu().numpy()  # type: ignore[attr-defined]
    state.model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            xb = torch.from_numpy((x[start:stop] - state.mean) / state.scale).to(device)
            sb = torch.from_numpy(
                (seq[sample[start:stop]] - seq_mean) / seq_scale
            ).to(device)
            lengths = torch.from_numpy((cutoff[start:stop] + 1).astype(np.int64)).to(device)
            logits = state.model.forward_rows(xb, sb, lengths)
            result[start:stop] = torch.sigmoid(logits).cpu().numpy()
    return result


def predict_evidence_risk_value(
    state: RiskModelState,
    features: np.ndarray,
    sequences: np.ndarray,
    sample_indices: np.ndarray,
    cutoffs: np.ndarray,
    device: torch.device,
    *,
    held_positions: np.ndarray | None = None,
    batch_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict calibrated-later risk scores and DP-distilled AUCST advantage."""

    if not isinstance(state.model, EvidenceStateRiskGRU):
        raise TypeError("state does not contain an evidence GRU")
    x = np.asarray(features, dtype=np.float32)
    seq = np.asarray(sequences, dtype=np.float32)
    sample = np.asarray(sample_indices, dtype=np.int64)
    cutoff = np.asarray(cutoffs, dtype=np.int64)
    held_position = (
        None if held_positions is None else np.asarray(held_positions, dtype=np.int64)
    )
    if seq.ndim == 4 and (
        held_position is None or held_position.shape != cutoff.shape
    ):
        raise ValueError("branch evidence prediction needs held positions")
    risk = np.empty(len(x), dtype=np.float32)
    value = np.empty(len(x), dtype=np.float32)
    seq_mean = state.model.sequence_mean.detach().cpu().numpy()  # type: ignore[attr-defined]
    seq_scale = state.model.sequence_scale.detach().cpu().numpy()  # type: ignore[attr-defined]
    advantage_mean = float(state.model.advantage_mean)  # type: ignore[attr-defined]
    advantage_scale = float(state.model.advantage_scale)  # type: ignore[attr-defined]
    state.model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            xb = torch.from_numpy((x[start:stop] - state.mean) / state.scale).to(device)
            selected_sequence = (
                seq[sample[start:stop], held_position[start:stop]]
                if seq.ndim == 4 else seq[sample[start:stop]]
            )
            sb = torch.from_numpy(
                (selected_sequence - seq_mean) / seq_scale
            ).to(device)
            lengths = torch.from_numpy(
                (cutoff[start:stop] + 1).astype(np.int64)
            ).to(device)
            risk_logits, normalized_value = state.model.forward_rows_both(
                xb, sb, lengths
            )
            risk[start:stop] = torch.sigmoid(risk_logits).cpu().numpy()
            value[start:stop] = (
                normalized_value.cpu().numpy() * advantage_scale + advantage_mean
            )
    return risk, value


def score_true_path_states(
    state: RiskModelState,
    history: np.ndarray,
    current: np.ndarray,
    tables: CandidateTables,
    geo: dict[str, np.ndarray],
    device: torch.device,
    *,
    return_values: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Score every candidate from every possible correct held state."""

    h = np.asarray(history, dtype=np.float32)
    c = np.asarray(current, dtype=np.float32)
    context = temporal_context(h, c)
    hidden = None
    branch_hidden = False
    if isinstance(state.model, EvidenceStateRiskGRU):
        branch_hidden = str(state.summary.get("kind", "")).startswith(
            "branch_conditioned"
        )
        seq = (
            branch_conditioned_evidence_sequences(h, c, tables, geo)
            if branch_hidden else evidence_sequence(h, c)
        )
        seq_mean = state.model.sequence_mean.detach().cpu().numpy()  # type: ignore[attr-defined]
        seq_scale = state.model.sequence_scale.detach().cpu().numpy()  # type: ignore[attr-defined]
        if branch_hidden:
            flat_sequence = seq.reshape(-1, h.shape[1], seq.shape[-1])
            flat_encoded = np.empty(
                (len(flat_sequence), h.shape[1], 24), dtype=np.float32
            )
        else:
            flat_sequence = seq
            flat_encoded = np.empty((len(h), h.shape[1], 24), dtype=np.float32)
        state.model.eval()
        with torch.no_grad():
            for start in range(0, len(flat_sequence), 4096):
                stop = min(start + 4096, len(flat_sequence))
                values = torch.from_numpy(
                    (flat_sequence[start:stop] - seq_mean) / seq_scale
                ).to(device)
                flat_encoded[start:stop] = state.model.encode_sequence(values).cpu().numpy()
        hidden = (
            flat_encoded.reshape(len(h), tables.path_nodes.shape[1], h.shape[1], 24)
            if branch_hidden else flat_encoded
        )
    k_count = len(tables.alphas)
    n, cutoffs = h.shape[:2]
    depths = tables.path_nodes.shape[1]
    scores = np.full((n, cutoffs, depths, 2 * k_count), np.inf, dtype=np.float32)
    values = np.full((n, cutoffs, depths, 2 * k_count), np.nan, dtype=np.float32)
    rows = np.arange(n)
    for cutoff in range(cutoffs):
        for position in range(depths):
            state_valid = position < tables.path_lengths
            if not state_valid.any():
                continue
            held = np.where(state_valid, tables.path_nodes[:, position], 0)
            for action in range(2 * k_count):
                alpha_index = action % k_count
                local = action >= k_count
                if local:
                    candidate = tables.branch_nodes[
                        alpha_index, rows, cutoff, position
                    ]
                else:
                    candidate = tables.global_nodes[alpha_index, :, cutoff]
                legal = state_valid & geo["anc"][held, candidate]
                legal &= geo["depth"][candidate] > geo["depth"][held]
                if not legal.any():
                    continue
                selected = np.flatnonzero(legal)
                x = candidate_features(
                    h[selected, cutoff], c[selected, cutoff],
                    held[selected], candidate[selected],
                    np.full(len(selected), tables.alphas[alpha_index]),
                    np.full(len(selected), local),
                    np.full(len(selected), cutoff), context[selected, cutoff], geo,
                )
                if hidden is None:
                    predicted = predict_risk(state, x, device)
                else:
                    result = np.empty(len(x), dtype=np.float32)
                    value_result = np.empty(len(x), dtype=np.float32)
                    advantage_mean = float(state.model.advantage_mean)  # type: ignore[attr-defined]
                    advantage_scale = float(state.model.advantage_scale)  # type: ignore[attr-defined]
                    with torch.no_grad():
                        for start in range(0, len(x), 65536):
                            stop = min(start + 65536, len(x))
                            xb = torch.from_numpy(
                                (x[start:stop] - state.mean) / state.scale
                            ).to(device)
                            hidden_values = (
                                hidden[selected[start:stop], position, cutoff]
                                if branch_hidden
                                else hidden[selected[start:stop], cutoff]
                            )
                            hb = torch.from_numpy(hidden_values).to(device)
                            logits, normalized_value = state.model.score_hidden_both(xb, hb)
                            result[start:stop] = torch.sigmoid(logits).cpu().numpy()
                            value_result[start:stop] = (
                                normalized_value.cpu().numpy() * advantage_scale
                                + advantage_mean
                            )
                    predicted = result
                scores[selected, cutoff, position, action] = predicted
                if hidden is not None:
                    values[selected, cutoff, position, action] = value_result
    return (scores, values) if return_values else scores


def rollout_controller(
    scores: np.ndarray,
    tables: CandidateTables,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
    threshold: float,
    family: str = "branch_local",
    base_threshold: float | None = None,
    decision_rule: str = "expected_information",
    values: np.ndarray | None = None,
    forced_hold_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    if family not in {"defer_only", "global", "branch_local"}:
        raise ValueError(f"unknown controller family {family}")
    if decision_rule not in {
        "deepest", "expected_information", "risk_budget", "risk_value"
    }:
        raise ValueError(f"unknown decision rule {decision_rule}")
    if decision_rule == "risk_value":
        if values is None or np.asarray(values).shape != np.asarray(scores).shape:
            raise ValueError("risk_value rollout requires one value per risk score")
    # The rich controller is a residual policy over its frozen base.  The
    # no-residual sentinel must therefore be exactly equal parcel-by-parcel to
    # an exact-history base, rather than merely equal in aggregate.  Enforce
    # that algebraic identity before entering action scoring/tie-breaking.
    if family != "defer_only" and threshold <= -1.0 and base_threshold is not None:
        if base_threshold >= 1.0:
            return rollout_controller(
                scores,
                tables,
                labels,
                geo,
                1.0,
                "defer_only",
                decision_rule="deepest",
                forced_hold_mask=forced_hold_mask,
            )
    n, cutoffs = scores.shape[:2]
    forced_hold = (
        np.zeros((n, cutoffs), dtype=bool)
        if forced_hold_mask is None
        else np.asarray(forced_hold_mask, dtype=bool)
    )
    if forced_hold.shape != (n, cutoffs):
        raise ValueError("forced hold mask must match [samples, cutoffs]")
    k_count = len(tables.alphas)
    actions = {
        "defer_only": np.asarray([0], dtype=np.int64),
        "global": np.arange(k_count, dtype=np.int64),
        "branch_local": np.arange(2 * k_count, dtype=np.int64),
    }[family]
    held = np.zeros(n, dtype=np.int32)
    position = np.zeros(n, dtype=np.int16)
    on_path = np.ones(n, dtype=bool)
    trajectory = np.empty((n, cutoffs), dtype=np.int32)
    selected_action = np.full((n, cutoffs), -1, dtype=np.int8)
    cumulative_alternative_risk = np.zeros(n, dtype=np.float64)
    row = np.arange(n)
    for cutoff in range(cutoffs):
        # Once a publication has left the true path, learned scores for that
        # off-path state are intentionally unavailable.  Deployment still
        # follows the frozen alpha=1 history proposal inside the wrong subtree;
        # doing the same here preserves the exact default-policy trajectory
        # without permitting a label-aware repair.
        inactive = np.flatnonzero(~on_path)
        if len(inactive):
            held[inactive] = _monotone_step(
                tables.global_nodes[0, inactive, cutoff], held[inactive], geo,
            )
        active = np.flatnonzero(on_path & ~forced_hold[:, cutoff])
        if len(active):
            pos = position[active]
            candidate_matrix = np.empty((len(active), len(actions)), dtype=np.int32)
            risk_matrix = np.empty((len(active), len(actions)), dtype=np.float32)
            value_matrix = (
                np.empty((len(active), len(actions)), dtype=np.float32)
                if decision_rule == "risk_value" else None
            )
            for column, action in enumerate(actions):
                alpha_index = int(action % k_count)
                if action >= k_count:
                    candidate_matrix[:, column] = tables.branch_nodes[
                        alpha_index, active, cutoff, pos
                    ]
                else:
                    candidate_matrix[:, column] = tables.global_nodes[
                        alpha_index, active, cutoff
                    ]
                risk_matrix[:, column] = scores[active, cutoff, pos, action]
                if value_matrix is not None:
                    value_matrix[:, column] = np.asarray(values)[
                        active, cutoff, pos, action
                    ]
            legal = geo["anc"][held[active, None], candidate_matrix]
            legal &= geo["depth"][candidate_matrix] > geo["depth"][held[active, None]]
            finite = np.isfinite(risk_matrix)
            if decision_rule in {"risk_budget", "risk_value"}:
                proposed_path_risk = 1.0 - (
                    (1.0 - cumulative_alternative_risk[active, None])
                    * (1.0 - np.where(finite, risk_matrix, 1.0))
                )
                safe = legal & finite & (proposed_path_risk <= float(threshold))
                # alpha=1/global is the residual baseline, not an alternative
                # that consumes the richer policy's incremental risk budget.
                baseline_column = int(np.flatnonzero(actions == 0)[0])
                safe[:, baseline_column] = False
            else:
                proposed_path_risk = None
                safe = legal & finite & (risk_matrix <= float(threshold))
            # Richer families are residual policies over the learned history-
            # defer controller.  Their action set must contain that baseline:
            # global alpha=1 remains legal at its separately frozen threshold
            # even when no alternative action passes the residual threshold.
            if family != "defer_only" and base_threshold is not None:
                baseline_column = int(np.flatnonzero(actions == 0)[0])
                safe[:, baseline_column] |= (
                    legal[:, baseline_column]
                    & np.isfinite(risk_matrix[:, baseline_column])
                    & (risk_matrix[:, baseline_column] <= float(base_threshold))
                )
            information = geo["info"][candidate_matrix]
            if decision_rule == "risk_value":
                assert value_matrix is not None
                objective = value_matrix * (1.0 - np.where(finite, risk_matrix, 1.0))
            elif decision_rule in {"expected_information", "risk_budget"}:
                bounded_risk = np.where(np.isfinite(risk_matrix), risk_matrix, 1.0)
                objective = information * (1.0 - bounded_risk)
            else:
                objective = information
            if decision_rule in {"risk_budget", "risk_value"} and base_threshold is not None:
                baseline_column = int(np.flatnonzero(actions == 0)[0])
                baseline_safe = safe[:, baseline_column] | (
                    legal[:, baseline_column]
                    & finite[:, baseline_column]
                    & (risk_matrix[:, baseline_column] <= float(base_threshold))
                )
                baseline_objective = (
                    np.maximum(objective[:, baseline_column], 0.0)
                    if decision_rule == "risk_value"
                    else information[:, baseline_column]
                )
                objective[:, baseline_column] = np.where(
                    baseline_safe, baseline_objective, -np.inf
                )
            objective = np.where(safe, objective, -np.inf)
            if decision_rule in {"risk_budget", "risk_value"} and base_threshold is not None:
                # Restore the separately calibrated baseline after applying
                # the alternative-action mask above.
                restored_baseline = (
                    baseline_objective
                    if decision_rule == "risk_value"
                    else information[:, baseline_column]
                )
                objective[:, baseline_column] = np.where(
                    baseline_safe, restored_baseline, -np.inf
                )
            best_objective = objective.max(axis=1)
            has_action = np.isfinite(best_objective)
            if decision_rule in {"expected_information", "risk_budget"}:
                # Holding a correct node retains its current information with
                # no additional publication risk.  A candidate must dominate
                # that counterfactual, not merely clear a risk threshold.
                has_action &= best_objective > geo["info"][held[active]] + 1e-12
            elif decision_rule == "risk_value":
                # A positive distilled advantage can override defer.  The
                # separately calibrated alpha=1 action remains a hard nested
                # fallback even when its value estimate is conservative.
                has_action &= best_objective > 0.0
                if base_threshold is not None:
                    has_action |= baseline_safe
            # Among equal-objective actions choose the lowest predicted risk.
            tied = safe & np.isclose(objective, best_objective[:, None], atol=1e-12)
            tie_risk = np.where(tied, risk_matrix, np.inf)
            best_column = tie_risk.argmin(axis=1)
            taking = active[has_action]
            if len(taking):
                chosen_column = best_column[has_action]
                chosen = candidate_matrix[has_action, chosen_column]
                held[taking] = chosen
                chosen_action = actions[chosen_column]
                selected_action[taking, cutoff] = chosen_action.astype(np.int8)
                if decision_rule in {"risk_budget", "risk_value"}:
                    alternative = chosen_action != 0
                    if alternative.any():
                        alt_rows = taking[alternative]
                        alt_columns = chosen_column[alternative]
                        chosen_risk = risk_matrix[has_action][alternative, alt_columns]
                        cumulative_alternative_risk[alt_rows] = 1.0 - (
                            (1.0 - cumulative_alternative_risk[alt_rows])
                            * (1.0 - chosen_risk)
                        )
                correct = geo["desc"][chosen, np.asarray(labels)[taking]]
                on_path[taking] &= correct
                correct_rows = taking[correct]
                if len(correct_rows):
                    matches = (
                        tables.path_nodes[correct_rows]
                        == held[correct_rows, None]
                    )
                    if not matches.any(axis=1).all():
                        raise AssertionError("correct controller node absent from true path")
                    position[correct_rows] = matches.argmax(axis=1).astype(np.int16)
        trajectory[:, cutoff] = held
    metrics = trajectory_metrics_per_parcel(
        trajectory, np.asarray(labels, dtype=np.int64), geo
    )
    return {
        "trajectory": trajectory,
        "selected_action": selected_action,
        "metrics_per_parcel": metrics,
        "action_rate": float((selected_action >= 0).mean()),
        "attenuation_parcel_rate": float(
            np.any((selected_action >= 0) & ((selected_action % k_count) > 0), axis=1).mean()
        ),
        "branch_local_parcel_rate": float(
            np.any(selected_action >= k_count, axis=1).mean()
        ),
        "mean_cumulative_alternative_risk": float(cumulative_alternative_risk.mean()),
        "max_cumulative_alternative_risk": float(cumulative_alternative_risk.max()),
        "forced_hold_rate": float(forced_hold.mean()),
    }


def _deltas(
    candidate: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    stable: np.ndarray,
) -> dict[str, float]:
    result = {
        f"{key}_delta": float(np.mean(candidate[key].astype(float) - reference[key].astype(float)))
        for key in ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")
    }
    result["stable_aucst_delta"] = (
        float(np.mean(candidate["aucst"][stable] - reference["aucst"][stable]))
        if stable.any() else 0.0
    )
    return result


def paired_group_bootstrap_ci(
    paired_difference: np.ndarray,
    groups: np.ndarray,
    *,
    replicates: int = 2000,
    seed: int = 20260730,
) -> dict[str, Any]:
    """Paired cluster bootstrap for a parcel-mean estimand.

    Resampled groups retain all member parcels and their original weights.
    CatCrops parcel IDs reduce this to a paired parcel bootstrap; spatial
    blocks remain the effective units for SandboxNL and NRW.
    """

    values = np.asarray(paired_difference, dtype=np.float64)
    group_values = np.asarray(groups).astype(str)
    if values.ndim != 1 or group_values.shape != values.shape:
        raise ValueError("paired bootstrap arrays differ")
    unique, inverse = np.unique(group_values, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 128):
        stop = min(start + 128, replicates)
        sampled = rng.integers(0, len(unique), size=(stop - start, len(unique)))
        estimates[start:stop] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        "estimate": float(values.mean()),
        "ci95": [float(lower), float(upper)],
        "replicates": int(replicates),
        "effective_groups": int(len(unique)),
        "seed": int(seed),
    }


def simultaneous_group_bootstrap_bounds(
    paired_differences: np.ndarray,
    groups: np.ndarray,
    *,
    replicates: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260730,
) -> dict[str, np.ndarray | float | int]:
    """Simultaneous one-sided upper/lower cluster-bootstrap policy bands."""

    values = np.asarray(paired_differences, dtype=np.float64)
    group_values = np.asarray(groups).astype(str)
    if values.ndim != 2 or group_values.shape != (len(values),):
        raise ValueError("simultaneous bootstrap shapes differ")
    unique, inverse = np.unique(group_values, return_inverse=True)
    sums = np.zeros((len(unique), values.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, values)
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    observed = values.mean(axis=0)
    upper_max = np.empty(replicates, dtype=np.float64)
    lower_max = np.empty(replicates, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for start in range(0, replicates, 64):
        stop = min(start + 64, replicates)
        sampled = rng.integers(0, len(unique), size=(stop - start, len(unique)))
        boot = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
        deviation = boot - observed[None, :]
        upper_max[start:stop] = deviation.max(axis=1)
        lower_max[start:stop] = (-deviation).max(axis=1)
    upper_radius = float(np.quantile(upper_max, 1.0 - alpha))
    lower_radius = float(np.quantile(lower_max, 1.0 - alpha))
    return {
        "estimate": observed,
        "lower": observed - lower_radius,
        "upper": observed + upper_radius,
        "upper_radius": upper_radius,
        "lower_radius": lower_radius,
        "replicates": int(replicates),
        "effective_groups": int(len(unique)),
        "alpha": float(alpha),
        "seed": int(seed),
    }


def select_controller_threshold(
    scores: np.ndarray,
    tables: CandidateTables,
    labels: np.ndarray,
    previous_one_based: np.ndarray,
    geo: dict[str, np.ndarray],
    family: str,
    base_threshold: float | None = None,
    decision_rule: str = "expected_information",
    values: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    safety_bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    reference_traj = _monotone_project(tables.global_nodes[0], geo)
    reference = trajectory_metrics_per_parcel(reference_traj, labels, geo)
    stable = previous_same_mask(previous_one_based, labels)
    frontier = []
    wrong_differences = []
    stable_aucst_differences = []
    for threshold in RISK_THRESHOLDS:
        rollout = rollout_controller(
            scores, tables, labels, geo, threshold, family,
            base_threshold=base_threshold,
            decision_rule=decision_rule,
            values=values,
        )
        metrics = rollout["metrics_per_parcel"]
        delta = _deltas(metrics, reference, stable)
        wrong_differences.append(
            metrics["mean_wrong"].astype(float) - reference["mean_wrong"].astype(float)
        )
        if stable.any():
            stable_aucst_differences.append(
                metrics["aucst"][stable].astype(float)
                - reference["aucst"][stable].astype(float)
            )
        frontier.append({
            "threshold": float(threshold),
            **delta,
            "action_rate": rollout["action_rate"],
            "attenuation_parcel_rate": rollout["attenuation_parcel_rate"],
            "branch_local_parcel_rate": rollout["branch_local_parcel_rate"],
            "mean_cumulative_alternative_risk": rollout["mean_cumulative_alternative_risk"],
        })

    certification: dict[str, Any]
    if groups is None:
        for row in frontier:
            row["mean_wrong_simultaneous_upper"] = row["mean_wrong_delta"]
            row["stable_aucst_simultaneous_lower"] = row["stable_aucst_delta"]
        certification = {
            "kind": "point_estimate_fallback",
            "replicates": 0,
            "fixed_policy_count": int(len(frontier)),
        }
    else:
        group_values = np.asarray(groups).astype(str)
        if group_values.shape != np.asarray(labels).shape:
            raise ValueError("selection safety groups differ from labels")
        wrong_band = simultaneous_group_bootstrap_bounds(
            np.stack(wrong_differences, axis=1),
            group_values,
            replicates=safety_bootstrap_replicates,
            seed=20260730,
        )
        if stable.any():
            stable_band = simultaneous_group_bootstrap_bounds(
                np.stack(stable_aucst_differences, axis=1),
                group_values[stable],
                replicates=safety_bootstrap_replicates,
                seed=20260731,
            )
            stable_lower = np.asarray(stable_band["lower"])
            stable_summary = {
                key: value
                for key, value in stable_band.items()
                if key not in ("estimate", "lower", "upper")
            }
        else:
            stable_lower = np.zeros(len(frontier), dtype=np.float64)
            stable_summary = {
                "effective_groups": 0,
                "replicates": 0,
                "reason": "no_previous_same_parcels",
            }
        wrong_upper = np.asarray(wrong_band["upper"])
        for index, row in enumerate(frontier):
            row["mean_wrong_simultaneous_upper"] = float(wrong_upper[index])
            row["stable_aucst_simultaneous_lower"] = float(stable_lower[index])
        if family != "defer_only" and base_threshold is not None and base_threshold >= 1.0:
            if not (
                np.array_equal(wrong_differences[0], np.zeros_like(wrong_differences[0]))
                and (
                    not stable.any()
                    or np.array_equal(
                        stable_aucst_differences[0],
                        np.zeros_like(stable_aucst_differences[0]),
                    )
                )
            ):
                raise AssertionError("exact nested reference has nonzero parcel differences")
            # This policy is algebraically identical to the reference for
            # every parcel, so its paired difference has no sampling
            # uncertainty.  A common unstudentized max-deviation radius from
            # the other policies must not be assigned to this zero-variance
            # member of the family.
            frontier[0]["mean_wrong_simultaneous_upper"] = 0.0
            frontier[0]["stable_aucst_simultaneous_lower"] = 0.0
        certification = {
            "kind": "selection_only_simultaneous_group_bootstrap_one_sided_bounds",
            "alpha": 0.05,
            "fixed_policy_count": int(len(frontier)),
            "wrong": {
                key: value
                for key, value in wrong_band.items()
                if key not in ("estimate", "lower", "upper")
            },
            "stable_aucst": stable_summary,
        }
    feasible = [
        row for row in frontier
        if row["mean_wrong_simultaneous_upper"] <= 0.002
        and row["stable_aucst_simultaneous_lower"] >= -0.005
    ]
    if not feasible:
        if family != "defer_only":
            raise AssertionError(
                "a certified nested baseline must make the residual family feasible: "
                f"family={family}, base_threshold={base_threshold}, "
                f"nested_row={frontier[0]}"
            )
        fallback = rollout_controller(
            scores, tables, labels, geo, 1.0, family,
            base_threshold=base_threshold,
            decision_rule=decision_rule,
            values=values,
        )
        fallback_metrics = fallback["metrics_per_parcel"]
        mismatches = {
            key: {
                "count": int(np.count_nonzero(fallback_metrics[key] != reference[key])),
                "max_abs": float(np.max(np.abs(
                    fallback_metrics[key].astype(float) - reference[key].astype(float)
                ))),
            }
            for key in reference
            if not np.array_equal(fallback_metrics[key], reference[key])
        }
        if mismatches:
            raise AssertionError(
                "risk threshold 1.0 must reproduce all history-reference metrics: "
                f"{mismatches}"
            )
        chosen = {
            "threshold": 1.0,
            **_deltas(fallback_metrics, reference, stable),
            "action_rate": fallback["action_rate"],
            "attenuation_parcel_rate": fallback["attenuation_parcel_rate"],
            "branch_local_parcel_rate": fallback["branch_local_parcel_rate"],
            "mean_cumulative_alternative_risk": fallback[
                "mean_cumulative_alternative_risk"
            ],
            "mean_wrong_simultaneous_upper": 0.0,
            "stable_aucst_simultaneous_lower": 0.0,
            "exact_history_reference_fallback": True,
        }
        reason = "no_certified_defer_threshold_use_exact_history_reference"
    else:
        chosen = max(feasible, key=lambda row: (row["aucst_delta"], -row["threshold"]))
        reason = "maximize_selection_aucst_under_frozen_safety"
    return {
        "chosen": chosen,
        "frontier": frontier,
        "reason": reason,
        "safety_certification": certification,
    }


def evaluate_frozen_controller(
    scores: np.ndarray,
    tables: CandidateTables,
    labels: np.ndarray,
    previous_one_based: np.ndarray,
    geo: dict[str, np.ndarray],
    threshold: float,
    family: str,
    oracle: OracleResult,
    base_threshold: float | None = None,
    decision_rule: str = "expected_information",
    values: np.ndarray | None = None,
) -> dict[str, Any]:
    reference_traj = _monotone_project(tables.global_nodes[0], geo)
    reference = trajectory_metrics_per_parcel(reference_traj, labels, geo)
    rollout = rollout_controller(
        scores, tables, labels, geo, threshold, family,
        base_threshold=base_threshold,
        decision_rule=decision_rule,
        values=values,
    )
    stable = previous_same_mask(previous_one_based, labels)
    delta = _deltas(rollout["metrics_per_parcel"], reference, stable)
    oracle_delta = float(np.mean(oracle.metrics_per_parcel["aucst"] - reference["aucst"]))
    recovery = delta["aucst_delta"] / oracle_delta if oracle_delta > 1e-12 else 0.0
    return {
        "threshold": float(threshold),
        "family": family,
        "reference": {key: float(value.mean()) for key, value in reference.items()},
        "method": {
            key: float(value.mean()) for key, value in rollout["metrics_per_parcel"].items()
        },
        "deltas": delta,
        "oracle_aucst_delta": oracle_delta,
        "oracle_recovery_fraction": float(recovery),
        "action_rate": rollout["action_rate"],
        "attenuation_parcel_rate": rollout["attenuation_parcel_rate"],
        "branch_local_parcel_rate": rollout["branch_local_parcel_rate"],
        "mean_cumulative_alternative_risk": rollout["mean_cumulative_alternative_risk"],
    }
