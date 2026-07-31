"""Stage N0 actionability probe for Direction A (evidence-first backbone).

This is a *gate*, not a method.  It asks a scope-limited question: do the
existing source S2 experts contain a learnable signal for *releasing* the
historical crop prior *before* the first irreversible wrong branch -- i.e. is
there an actionable improvement available from the current-season expert at the
moment the history expert is about to commit to a wrong branch?

Everything here is source-only and cache-only on N0a: it consumes the per-cutoff
``source_prefix_logits.npz`` already written by the positive-backbone trainers
(``train_catcrops_positive`` / ``train_catcrops_first_passage``).  No checkpoint
is retrained in N0a and no 2023 file is ever loaded.

Frozen semantics (see PTCR_DIRECTION_A_N0_GATE_2026-07-29.md):

* The router holds a published tree node that only descends (irreversible).
* ``prior_harm(t)``: from the shared held node, the history expert would descend
  into a branch that is not an ancestor of the label -- the first such cutoff
  while the held node is still on the true path.
* ``actionable_release(t)``: ``prior_harm(t)`` AND the current-only expert, from
  the same held node, descends to a node still on the true path with strictly
  more information.  Evaluated before the wrong publish, from the shared state,
  never by comparing two independently projected trajectories.
* Once a parcel publishes a wrong node it leaves the risk set; a later release
  cannot repair it (irreversibility).

The probe target is ``actionable_release`` on at-risk rows only; the true-path
margin is used solely to build labels and evaluate, never as a probe input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ptcr.confusion_tree import load_tree_artifact, tree_fingerprint
from ptcr.eval_occupancy_ltt import _paired_bootstrap_mean_ci
from ptcr.probe_catcrops_cair import CausalRiskProbe, binary_auc
from ptcr.strong_baselines_cache import hsc_independent_grid
from ptcr.train_catcrops_baseline import MONTH_ENDS
from ptcr.train_catcrops_first_passage import (
    _select_hsc_threshold,
    _softmax,
    _trajectory_metrics,
)

# ---------------------------------------------------------------------------
# Frozen constants (pre-registered before any seed6 result is read)
# ---------------------------------------------------------------------------

RISK_LIMIT = 0.080
THETA_GRID = np.linspace(0.01, 0.99, 99)
N_CUTOFFS = len(MONTH_ENDS)
EARLY_HORIZON = 180
EARLY_CUTOFFS = [i for i, day in enumerate(MONTH_ENDS) if day <= EARLY_HORIZON]  # first 6
FULL_HORIZON = float(MONTH_ENDS[-1])

PROBE_EPOCHS = 30
PROBE_LR = 1e-3
PROBE_WEIGHT_DECAY = 1e-4
PROBE_BATCH = 4096
PROBE_SEED = 2026
N_FOLDS = 5
FOLD_SEED = 20260729
RELEASE_GRID = np.array(
    [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
     0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
)  # 0.0 == never-release sentinel

G1_ORACLE_AUCST = 0.01
G1_ORACLE_WRONG = 0.002
G2_RECOVERY_FRACTION = 0.50
G2_PROBE_AUCST = 0.005
G3_STABLE_AUCST = -0.005
G3_FALSE_RELEASE = 0.10
G5_EARLY_GAIN_FRACTION = 0.25


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _indices_hash(indices: np.ndarray) -> str:
    values = np.sort(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def load_expert(run_dir: Path, context_root: Path) -> dict[str, Any]:
    """Load one expert's frozen source logits + partition + previous-crop context.

    Mirrors ``oracle_rotation_routing_catcrops_positive._load`` without modifying
    any historical entry point.  Reads source files only.
    """

    run_dir = Path(run_dir)
    logits = np.load(run_dir / "source_prefix_logits.npz")
    partition = np.load(run_dir / "source_development_partition.npz")
    selection_idx = np.asarray(partition["selection_indices"], dtype=np.int64)
    heldout_idx = np.asarray(partition["heldout_source_indices"], dtype=np.int64)
    context = np.load(Path(context_root) / "context.npy", mmap_mode="r")
    arrays = {
        "selection_logits": np.asarray(logits["selection_logits"], dtype=np.float32),
        "selection_labels": np.asarray(logits["selection_labels"], dtype=np.int64),
        "evaluation_logits": np.asarray(logits["evaluation_logits"], dtype=np.float32),
        "evaluation_labels": np.asarray(logits["evaluation_labels"], dtype=np.int64),
        "selection_previous_class": np.asarray(context[selection_idx, 0], dtype=np.int64),
        "evaluation_previous_class": np.asarray(context[heldout_idx, 0], dtype=np.int64),
        "selection_indices": selection_idx,
        "heldout_source_indices": heldout_idx,
    }
    return {
        "run_dir": str(run_dir),
        "logits_sha256": _sha256(run_dir / "source_prefix_logits.npz"),
        "partition_sha256": _sha256(run_dir / "source_development_partition.npz"),
        "selection_indices_sha256": _indices_hash(selection_idx),
        "heldout_source_indices_sha256": _indices_hash(heldout_idx),
        "arrays": arrays,
    }


def _assert_paired(experts: list[dict[str, Any]], split: str) -> None:
    base = experts[0]["arrays"]
    for expert in experts[1:]:
        other = expert["arrays"]
        if not np.array_equal(base[f"{split}_labels"], other[f"{split}_labels"]):
            raise ValueError(f"{split} labels differ between experts")
        if not np.array_equal(base["selection_indices"], other["selection_indices"]):
            raise ValueError("selection partition differs between experts")
        if not np.array_equal(base["heldout_source_indices"], other["heldout_source_indices"]):
            raise ValueError("heldout partition differs between experts")


# ---------------------------------------------------------------------------
# Tree geometry + irreversible router simulation
# ---------------------------------------------------------------------------

def build_geometry(hierarchy: Any) -> dict[str, np.ndarray]:
    """Precompute ancestor matrix, leaf-descendant mask, depth, info."""

    desc = np.asarray(hierarchy.descendants, dtype=bool)            # [n_nodes, n_classes]
    info = np.asarray(hierarchy.information_coverage, dtype=np.float64)
    parent = np.asarray(hierarchy.parent, dtype=np.int64)
    n_nodes = int(hierarchy.n_nodes)
    anc = np.zeros((n_nodes, n_nodes), dtype=bool)  # anc[i, j] = i is ancestor-or-self of j
    for node in range(n_nodes):
        cursor = node
        while cursor >= 0:
            anc[cursor, node] = True
            cursor = int(parent[cursor])
    depth = np.asarray(hierarchy.depths, dtype=np.int64)
    return {"anc": anc, "desc": desc, "info": info, "depth": depth}


def _monotone_step(indep: np.ndarray, held: np.ndarray, geo: dict[str, np.ndarray]) -> np.ndarray:
    """Descend to ``indep`` iff it is a descendant-or-self of ``held`` and not
    shallower; otherwise stay at ``held`` (one irreversible step)."""

    legal = geo["anc"][held, indep]
    deeper = geo["depth"][indep] >= geo["depth"][held]
    return np.where(legal & deeper, indep, held)


def _monotone_project(indep: np.ndarray, geo: dict[str, np.ndarray]) -> np.ndarray:
    """Cumulative monotone projection of independent nodes [N, T] -> trajectory."""

    n, T = indep.shape
    held = np.zeros(n, dtype=np.int64)  # ROOT
    traj = np.empty((n, T), dtype=np.int64)
    for t in range(T):
        held = _monotone_step(indep[:, t].astype(np.int64), held, geo)
        traj[:, t] = held
    return traj


def compute_actionable(
    h_indep: np.ndarray,
    c_indep: np.ndarray,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Per (parcel, cutoff): prior_harm + actionable_release.

    Pre-release held state equals the history-only monotone trajectory, so the
    labels are computable in one forward pass with no inline routing loop (no
    threshold circularity).  ``actionable_release`` is defined only on at-risk
    rows (history correct through t-1).
    """

    h_indep = h_indep.astype(np.int64)
    c_indep = c_indep.astype(np.int64)
    n, T = h_indep.shape
    desc = geo["desc"]
    info = geo["info"]
    traj_h = _monotone_project(h_indep, geo)
    correct_h = desc[traj_h, labels[:, None]]                       # [N, T]
    at_risk_before = np.ones((n, T), dtype=bool)
    at_risk_before[:, 1:] = np.cumprod(correct_h[:, :-1], axis=1).astype(bool)
    prior_harm = (~correct_h) & at_risk_before
    held_before = np.concatenate(
        [np.zeros((n, 1), dtype=np.int64), traj_h[:, :-1]], axis=1
    )  # held entering cutoff t = traj_h[t-1], ROOT at t=0
    actionable = np.zeros((n, T), dtype=bool)
    info_gain_over_held = np.zeros((n, T), dtype=np.float64)
    for t in range(T):
        c_cand = _monotone_step(c_indep[:, t], held_before[:, t], geo)
        c_correct = desc[c_cand, labels]
        gain = info[c_cand] - info[held_before[:, t]]
        actionable[:, t] = prior_harm[:, t] & c_correct & (gain > 0)
        info_gain_over_held[:, t] = gain
    release_time = np.full(n, -1, dtype=np.int64)
    for t in range(T):
        fresh = actionable[:, t] & (release_time < 0)
        release_time[fresh] = t
    return {
        "traj_h": traj_h,
        "correct_h": correct_h,
        "at_risk_before": at_risk_before,
        "prior_harm": prior_harm,
        "actionable": actionable,
        "release_time": release_time,
        "info_gain_over_held": info_gain_over_held,
    }


def route_with_labels(
    h_indep: np.ndarray,
    c_indep: np.ndarray,
    labels: np.ndarray,
    release_mask: np.ndarray,
    geo: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Irreversible router from a shared held state.

    Default expert = history; once released the parcel follows current-only
    forever.  ``release_mask[:, t]`` fires only while the parcel is still on the
    true path and not yet released, so a wrong publish can never be repaired.
    """

    h_indep = h_indep.astype(np.int64)
    c_indep = c_indep.astype(np.int64)
    n, T = h_indep.shape
    desc = geo["desc"]
    held = np.zeros(n, dtype=np.int64)
    released = np.zeros(n, dtype=bool)
    on_path = np.ones(n, dtype=bool)
    ever_wrong = np.zeros(n, dtype=bool)
    traj = np.empty((n, T), dtype=np.int64)
    for t in range(T):
        h_cand = _monotone_step(h_indep[:, t], held, geo)
        c_cand = _monotone_step(c_indep[:, t], held, geo)
        h_correct = desc[h_cand, labels]
        c_correct = desc[c_cand, labels]
        do_release = release_mask[:, t] & on_path & ~released
        take_current = released | do_release
        held = np.where(take_current, c_cand, h_cand)
        released |= do_release
        published_correct = np.where(take_current, c_correct, h_correct)
        on_path &= published_correct
        ever_wrong |= ~published_correct
        traj[:, t] = held
    return {"traj": traj, "released": released, "on_path": on_path, "ever_wrong": ever_wrong}


# ---------------------------------------------------------------------------
# Per-parcel metrics from a trajectory
# ---------------------------------------------------------------------------

def _trapezoid_per_parcel(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.concatenate([np.zeros((values.shape[0], 1)), values], axis=1)
    return 0.5 * np.sum((y[:, 1:] + y[:, :-1]) * np.diff(x)[None, :], axis=1)


def trajectory_metrics_per_parcel(
    traj: np.ndarray, labels: np.ndarray, geo: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    desc = geo["desc"]
    info = geo["info"]
    n, T = traj.shape
    correct = desc[traj, labels[:, None]]
    cspec = correct.astype(np.float64) * info[traj]
    wrong = 1.0 - correct.astype(np.float64)
    cutoff_days = np.asarray(MONTH_ENDS, dtype=np.float64)[:T]
    x_full = np.concatenate([[0.0], cutoff_days])
    aucst = _trapezoid_per_parcel(cspec, x_full) / x_full[-1]
    early_idx = np.array([i for i in range(T) if cutoff_days[i] <= EARLY_HORIZON], dtype=np.int64)
    x_early = np.concatenate([[0.0], cutoff_days[early_idx]])
    early_aucst = _trapezoid_per_parcel(cspec[:, early_idx], x_early) / x_early[-1]
    return {
        "aucst": aucst,
        "early_aucst": early_aucst,
        "mean_wrong": wrong.mean(axis=1),
        "early_wrong": wrong[:, early_idx].mean(axis=1),
        "ever_wrong": (~correct).any(axis=1),
        "final_info": info[traj[:, -1]],
    }


def aggregate_metrics(per_parcel: dict[str, np.ndarray]) -> dict[str, float]:
    return {key: float(np.mean(values)) for key, values in per_parcel.items()}


def previous_same_mask(previous_class: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """previous_class encoding: 0 = unknown, else class_index + 1."""

    return previous_class == (labels + 1)


def evaluate_split(
    h_indep: np.ndarray,
    c_indep: np.ndarray,
    labels: np.ndarray,
    previous_class: np.ndarray,
    release_mask: np.ndarray,
    geo: dict[str, np.ndarray],
) -> dict[str, Any]:
    routed = route_with_labels(h_indep, c_indep, labels, release_mask, geo)
    metrics = trajectory_metrics_per_parcel(routed["traj"], labels, geo)
    return {
        "per_parcel": metrics,
        "released": routed["released"],
        "on_path": routed["on_path"],
        "ever_wrong": routed["ever_wrong"],
        "aggregate": aggregate_metrics(metrics),
        "previous_same": previous_same_mask(previous_class, labels),
    }


# ---------------------------------------------------------------------------
# Oracle: threshold family + frozen theta_oracle
# ---------------------------------------------------------------------------

def select_theta_oracle(
    history_sel_post: np.ndarray,
    current_sel_post: np.ndarray,
    labels_sel: np.ndarray,
    hierarchy: Any,
    geo: dict[str, np.ndarray],
    *,
    risk_limit: float = RISK_LIMIT,
) -> dict[str, Any]:
    """Pick the unique theta maximizing oracle AUCST subject to selection risk.

    For every theta the risk-set oracle is simulated independently on selection
    (its own prior_harm / actionable / trajectory), so the threshold that defines
    the label never depends on the trajectory chosen afterwards.
    """

    h_grid = hsc_independent_grid(hierarchy, history_sel_post, THETA_GRID)  # [K, N, T]
    c_grid = hsc_independent_grid(hierarchy, current_sel_post, THETA_GRID)
    frontier = []
    for k, theta in enumerate(THETA_GRID):
        signals = compute_actionable(h_grid[k], c_grid[k], labels_sel, geo)
        routed = route_with_labels(h_grid[k], c_grid[k], labels_sel, signals["actionable"], geo)
        metrics = trajectory_metrics_per_parcel(routed["traj"], labels_sel, geo)
        frontier.append({
            "theta": float(theta),
            "aucst": float(metrics["aucst"].mean()),
            "wrong": float(metrics["mean_wrong"].mean()),
            "release_rate": float(routed["released"].mean()),
        })
    feasible = [row for row in frontier if row["wrong"] <= risk_limit + 1e-12]
    if not feasible:
        raise RuntimeError("no oracle theta meets the source risk limit on selection")
    chosen = max(feasible, key=lambda row: (row["aucst"], -row["wrong"]))
    return {"theta_oracle": chosen["theta"], "frontier": frontier, "chosen": chosen}


# ---------------------------------------------------------------------------
# Dual-stream causal features (label-free, <=t)
# ---------------------------------------------------------------------------

FEATURE_NAMES = (
    "h_top1_mass", "h_margin", "h_entropy", "h_argmax_stable",
    "c_top1_mass", "c_margin", "c_entropy", "c_argmax_stable",
    "js_divergence_hc", "argmax_conflict_hc", "margin_diff_c_minus_h",
    "top1_diff_c_minus_h", "prev_crop_prob_h", "prev_crop_prob_decline_h",
    "h_branch_mass_erosion", "cutoff_time",
)


def build_features(
    history_post: np.ndarray,
    current_post: np.ndarray,
    previous_class: np.ndarray,
    hierarchy: Any,
) -> np.ndarray:
    """[N, T, len(FEATURE_NAMES)] causal features.  No true-path quantity."""

    h = np.asarray(history_post, dtype=np.float64)
    c = np.asarray(current_post, dtype=np.float64)
    n, T, classes = h.shape
    eps = 1e-12
    h_sort = np.sort(h, axis=2)
    c_sort = np.sort(c, axis=2)
    h_top1, c_top1 = h_sort[:, :, -1], c_sort[:, :, -1]
    h_margin = h_sort[:, :, -1] - h_sort[:, :, -2]
    c_margin = c_sort[:, :, -1] - c_sort[:, :, -2]
    h_entropy = -(h * np.log(np.clip(h, eps, 1.0))).sum(axis=2) / math.log(classes)
    c_entropy = -(c * np.log(np.clip(c, eps, 1.0))).sum(axis=2) / math.log(classes)
    h_argmax = h.argmax(axis=2)
    c_argmax = c.argmax(axis=2)
    h_argmax_stable = np.ones((n, T), dtype=np.float64)
    c_argmax_stable = np.ones((n, T), dtype=np.float64)
    h_argmax_stable[:, 1:] = (h_argmax[:, 1:] == h_argmax[:, :-1]).astype(np.float64)
    c_argmax_stable[:, 1:] = (c_argmax[:, 1:] == c_argmax[:, :-1]).astype(np.float64)
    m = 0.5 * (h + c)
    js = 0.5 * (
        np.sum(h * (np.log(np.clip(h, eps, 1.0)) - np.log(np.clip(m, eps, 1.0))), axis=2)
        + np.sum(c * (np.log(np.clip(c, eps, 1.0)) - np.log(np.clip(m, eps, 1.0))), axis=2)
    )
    argmax_conflict = (h_argmax != c_argmax).astype(np.float64)
    margin_diff = c_margin - h_margin
    top1_diff = c_top1 - h_top1
    prev_valid = previous_class > 0
    prev_idx = np.where(prev_valid, previous_class - 1, 0)
    prev_crop_prob = np.where(
        prev_valid[:, None],
        np.take_along_axis(h, prev_idx[:, None, None].repeat(T, axis=1), axis=2).squeeze(-1),
        0.0,
    )
    prev_crop_decline = np.maximum.accumulate(prev_crop_prob, axis=1) - prev_crop_prob
    # history selected-branch mass erosion (label-free: argmax-leaf subtree mass)
    mass = h @ np.asarray(hierarchy.descendants, dtype=np.float64).T  # [N, T, n_nodes]
    h_branch_mass = np.take_along_axis(mass, h_argmax[:, :, None], axis=2).squeeze(-1)
    erosion = np.zeros((n, T), dtype=np.float64)
    erosion[:, 1:] = np.maximum(0.0, h_branch_mass[:, :-1] - h_branch_mass[:, 1:])
    erosion = np.cumsum(erosion, axis=1)
    cutoff_time = np.broadcast_to(
        (np.arange(T, dtype=np.float64) / max(T - 1, 1))[None, :], (n, T)
    )
    return np.stack(
        (
            h_top1, h_margin, h_entropy, h_argmax_stable,
            c_top1, c_margin, c_entropy, c_argmax_stable,
            js, argmax_conflict, margin_diff, top1_diff,
            prev_crop_prob, prev_crop_decline, erosion, cutoff_time,
        ),
        axis=-1,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Group K-fold probe (by parcel) + frozen release-threshold rule
# ---------------------------------------------------------------------------

def group_kfold_by_parcel(parcel_ids: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign each parcel (all its cutoffs) to one fold via a fixed id hash."""

    parcel_ids = np.asarray(parcel_ids, dtype=np.int64)
    digests = np.array(
        [int(hashlib.sha256(int(pid).to_bytes(8, "big", signed=True)).hexdigest()[:8], 16)
         for pid in parcel_ids],
        dtype=np.int64,
    )
    order = np.argsort(digests, kind="stable")
    assignment = np.empty(len(parcel_ids), dtype=np.int64)
    assignment[order] = np.arange(len(parcel_ids)) % n_folds
    # seed only guards against pathological ties; assignment is a pure function
    # of parcel id + n_folds otherwise.
    _ = seed
    return assignment


def fit_probe(
    features: np.ndarray, labels: np.ndarray, device: torch.device
) -> tuple[CausalRiskProbe, np.ndarray, np.ndarray]:
    """CausalRiskProbe with class weight = negatives/positives (frozen formula)."""

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    positives = float(labels.sum())
    negatives = float(len(labels) - positives)
    pos_weight = torch.tensor([negatives / positives if positives > 0 else 1.0], device=device)
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(features.std(axis=0, dtype=np.float64).astype(np.float32), 1e-6)
    standardized = (features - mean) / scale
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(standardized), torch.from_numpy(labels)
    )
    generator = torch.Generator().manual_seed(PROBE_SEED)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=PROBE_BATCH, shuffle=True, generator=generator, num_workers=0
    )
    torch.manual_seed(PROBE_SEED)
    model = CausalRiskProbe(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PROBE_LR, weight_decay=PROBE_WEIGHT_DECAY)
    for _ in range(PROBE_EPOCHS):
        model.train()
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            loss = F.binary_cross_entropy_with_logits(
                model(batch_features), batch_labels, pos_weight=pos_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    return model, mean, scale


@torch.no_grad()
def predict_probe(
    model: CausalRiskProbe, features: np.ndarray, mean: np.ndarray, scale: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    features = (np.asarray(features, dtype=np.float32) - mean) / scale
    scores = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), 8192):
        stop = min(start + 8192, len(features))
        scores[start:stop] = model(torch.from_numpy(features[start:stop]).to(device)).sigmoid().cpu().numpy()
    return scores


def select_release_threshold(metrics_by_threshold: dict[float, dict[str, float]]) -> tuple[float, str]:
    """Frozen: among feasible candidates maximize overall AUCST; else never-release."""

    feasible = []
    for threshold, metrics in metrics_by_threshold.items():
        if threshold == 0.0:
            continue
        if metrics["wrong_delta"] <= G1_ORACLE_WRONG and metrics["stable_aucst_delta"] >= G3_STABLE_AUCST:
            feasible.append((threshold, metrics))
    if not feasible:
        return 0.0, "never_release_no_feasible_candidate"
    chosen = max(feasible, key=lambda item: (item[1]["aucst_delta"], -item[1]["wrong_delta"]))
    return chosen[0], "max_overall_aucst_among_feasible"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _load_parcel_ids(run_dir: Path, parcel_ids_path: Path | None, n: int) -> np.ndarray:
    if parcel_ids_path is not None:
        ids = np.asarray(np.load(parcel_ids_path), dtype=np.int64)
        if len(ids) != n:
            raise ValueError("parcel_ids length does not match selection parcels")
        return ids
    return np.arange(n, dtype=np.int64)  # stable row-index fallback


def _rows_where(mask_2d: np.ndarray, parcel_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if parcel_mask is None:
        return np.where(mask_2d)
    combined = mask_2d & parcel_mask[:, None]
    return np.where(combined)


def run_n0a(
    reference_dir: Path,
    release_dir: Path,
    context_root: Path,
    tree_artifact: Path,
    output: Path,
    *,
    device: str = "cpu",
    parcel_ids_path: Path | None = None,
    commit_hash: str | None = None,
) -> dict[str, Any]:
    """Seed6 N0a actionability probe from cached logits only.

    ``reference_dir`` = two_year/static/risk080, ``release_dir`` = current_year/
    none/risk080.  No expert is retrained; no 2023 file is loaded.
    """

    device_t = torch.device(device)
    hierarchy, tree_metadata = load_tree_artifact(tree_artifact)
    geo = build_geometry(hierarchy)
    ref = load_expert(reference_dir, context_root)
    rel = load_expert(release_dir, context_root)
    _assert_paired([ref, rel], "selection")
    _assert_paired([ref, rel], "evaluation")

    splits = {}
    for split in ("selection", "evaluation"):
        a = ref["arrays"]
        b = rel["arrays"]
        splits[split] = {
            "history_post": _softmax(a[f"{split}_logits"]),
            "current_post": _softmax(b[f"{split}_logits"]),
            "labels": a[f"{split}_labels"],
            "previous_class": a[f"{split}_previous_class"],
        }

    # Sanity: the local logits -> posterior -> independent-grid -> monotone ->
    # metrics pipeline must reproduce the cached aggregate for the reference
    # expert's own selection threshold.  Drift here aborts the run.
    sanity = {}
    for split in ("selection", "evaluation"):
        post = splits[split]["history_post"]
        labels = splits[split]["labels"]
        threshold, _ = _select_hsc_threshold(hierarchy, post, labels, risk_limit=RISK_LIMIT)
        cached = _trajectory_metrics(hierarchy, post, labels, threshold)
        indep = hsc_independent_grid(hierarchy, post, np.array([threshold]))[0]
        traj = _monotone_project(indep, geo)
        mine = aggregate_metrics(trajectory_metrics_per_parcel(traj, labels, geo))
        key_map = {"aucst": "aucst", "wrong": "mean_wrong", "final_information": "final_info"}
        for cached_key, mine_key in key_map.items():
            if abs(mine[mine_key] - cached[cached_key]) > 1e-6:
                raise RuntimeError(
                    f"sanity drift on {split}/{cached_key}: pipeline={mine[mine_key]:.8f} "
                    f"cached={cached[cached_key]:.8f}"
                )
        sanity[split] = {"threshold": threshold, "cached_aggregate": cached, "pipeline_aggregate": mine}

    # Oracle: pick theta on selection, freeze, evaluate once.
    theta_sel = select_theta_oracle(
        splits["selection"]["history_post"], splits["selection"]["current_post"],
        splits["selection"]["labels"], hierarchy, geo,
    )
    theta_oracle = theta_sel["theta_oracle"]
    k_oracle = int(np.argmin(np.abs(THETA_GRID - theta_oracle)))

    sel_h_grid = hsc_independent_grid(hierarchy, splits["selection"]["history_post"], np.array([theta_oracle]))
    sel_c_grid = hsc_independent_grid(hierarchy, splits["selection"]["current_post"], np.array([theta_oracle]))
    eval_h_grid = hsc_independent_grid(hierarchy, splits["evaluation"]["history_post"], np.array([theta_oracle]))
    eval_c_grid = hsc_independent_grid(hierarchy, splits["evaluation"]["current_post"], np.array([theta_oracle]))
    sel_h, sel_c = sel_h_grid[0], sel_c_grid[0]
    eval_h, eval_c = eval_h_grid[0], eval_c_grid[0]

    sel_signals = compute_actionable(sel_h, sel_c, splits["selection"]["labels"], geo)
    actionable_sel = sel_signals["actionable"]
    at_risk_sel = sel_signals["at_risk_before"].copy()

    eval_signals = compute_actionable(eval_h, eval_c, splits["evaluation"]["labels"], geo)

    # Reference (no release) on evaluation.
    reference_eval = evaluate_split(
        eval_h, eval_c, splits["evaluation"]["labels"],
        splits["evaluation"]["previous_class"],
        np.zeros_like(eval_signals["actionable"]), geo,
    )
    # Oracle (ground-truth actionable) on evaluation.
    oracle_eval = evaluate_split(
        eval_h, eval_c, splits["evaluation"]["labels"],
        splits["evaluation"]["previous_class"],
        eval_signals["actionable"], geo,
    )

    # Probe: 5-fold OOF by parcel on selection; predict ALL rows of held-out fold.
    sel_features = build_features(
        splits["selection"]["history_post"], splits["selection"]["current_post"],
        splits["selection"]["previous_class"], hierarchy,
    )
    n_sel = len(splits["selection"]["labels"])
    parcel_ids = _load_parcel_ids(reference_dir, parcel_ids_path, n_sel)
    folds = group_kfold_by_parcel(parcel_ids, N_FOLDS, FOLD_SEED)
    oof_scores = np.zeros((n_sel, N_CUTOFFS), dtype=np.float32)
    for fold in range(N_FOLDS):
        train_parcels = folds != fold
        valid_parcels = folds == fold
        train_rows = _rows_where(at_risk_sel, train_parcels)
        model, mean, scale = fit_probe(
            sel_features[train_rows], actionable_sel[train_rows].astype(np.float32), device_t
        )
        valid_rows = _rows_where(np.ones((n_sel, N_CUTOFFS), dtype=bool), valid_parcels)
        oof_scores[valid_rows] = predict_probe(model, sel_features[valid_rows], mean, scale, device_t)

    # Frozen release-threshold selection on selection OOF (routed by the probe).
    ref_sel = evaluate_split(
        sel_h, sel_c, splits["selection"]["labels"],
        splits["selection"]["previous_class"],
        np.zeros_like(actionable_sel), geo,
    )
    metrics_by_threshold: dict[float, dict[str, float]] = {}
    for threshold in RELEASE_GRID:
        mask = np.zeros_like(oof_scores, dtype=bool) if threshold == 0.0 else (oof_scores >= threshold)
        routed = evaluate_split(
            sel_h, sel_c, splits["selection"]["labels"],
            splits["selection"]["previous_class"], mask, geo,
        )
        stable = routed["previous_same"]
        metrics_by_threshold[float(threshold)] = {
            "aucst_delta": routed["aggregate"]["aucst"] - ref_sel["aggregate"]["aucst"],
            "wrong_delta": routed["aggregate"]["mean_wrong"] - ref_sel["aggregate"]["mean_wrong"],
            "stable_aucst_delta": routed["per_parcel"]["aucst"][stable].mean()
            - ref_sel["per_parcel"]["aucst"][stable].mean(),
        }
    release_threshold, release_reason = select_release_threshold(metrics_by_threshold)

    # Retrain probe on full selection; predict every evaluation row once.
    train_rows_full = _rows_where(at_risk_sel, np.ones(n_sel, dtype=bool))
    full_model, full_mean, full_scale = fit_probe(
        sel_features[train_rows_full], actionable_sel[train_rows_full].astype(np.float32), device_t
    )
    eval_features = build_features(
        splits["evaluation"]["history_post"], splits["evaluation"]["current_post"],
        splits["evaluation"]["previous_class"], hierarchy,
    )
    n_eval = len(splits["evaluation"]["labels"])
    eval_scores = predict_probe(
        full_model, eval_features.reshape(n_eval * N_CUTOFFS, len(FEATURE_NAMES)),
        full_mean, full_scale, device_t,
    ).reshape(n_eval, N_CUTOFFS)
    probe_mask = (
        np.zeros_like(eval_scores, dtype=bool) if release_threshold == 0.0
        else (eval_scores >= release_threshold)
    )
    probe_eval = evaluate_split(
        eval_h, eval_c, splits["evaluation"]["labels"],
        splits["evaluation"]["previous_class"], probe_mask, geo,
    )

    result = _assemble_result(
        reference_eval=reference_eval,
        oracle_eval=oracle_eval,
        probe_eval=probe_eval,
        eval_previous_class=splits["evaluation"]["previous_class"],
        eval_labels=splits["evaluation"]["labels"],
        theta_oracle=theta_oracle,
        theta_frontier=theta_sel["frontier"],
        release_threshold=release_threshold,
        release_reason=release_reason,
        metrics_by_threshold=metrics_by_threshold,
        oof_auc=_oof_metrics(actionable_sel, at_risk_sel, oof_scores)["auc"],
        oof_auprc=_oof_metrics(actionable_sel, at_risk_sel, oof_scores)["auprc"],
        oof_prevalence=float(actionable_sel[at_risk_sel].mean()) if at_risk_sel.any() else 0.0,
        sanity=sanity,
        provenance={
            "reference_dir": ref["run_dir"],
            "release_dir": rel["run_dir"],
            "reference_logits_sha256": ref["logits_sha256"],
            "release_logits_sha256": rel["logits_sha256"],
            "partition_sha256": ref["partition_sha256"],
            "tree_artifact_sha256": _sha256(tree_artifact),
            "tree_fingerprint": tree_fingerprint(hierarchy),
            "theta_oracle": theta_oracle,
            "k_oracle": k_oracle,
            "release_threshold": release_threshold,
            "cutoff_grid": [int(day) for day in MONTH_ENDS],
            "risk_limit": RISK_LIMIT,
            "n_folds": N_FOLDS,
            "fold_seed": FOLD_SEED,
            "probe_seed": PROBE_SEED,
            "class_weight_formula": "negatives/positives",
            "git_commit": commit_hash if commit_hash else _git_commit(),
            "target_data_read": False,
        },
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "n0a_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Standard average precision (sum of precision at positive ranks / #positives)."""

    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    targets = labels[order].astype(np.float64)
    tp = np.cumsum(targets)
    precision = tp / np.arange(1, len(targets) + 1)
    return float((precision * targets).sum() / positives)


def _oof_metrics(
    actionable: np.ndarray, at_risk: np.ndarray, oof_scores: np.ndarray
) -> dict[str, float]:
    rows = at_risk
    if not rows.any():
        return {"auc": 0.0, "auprc": 0.0}
    labels = actionable[rows].astype(np.int64)
    scores = oof_scores[rows].astype(np.float64)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return {"auc": 0.0, "auprc": 0.0}
    return {"auc": binary_auc(labels, scores), "auprc": _average_precision(labels, scores)}


def _assemble_result(**kwargs: Any) -> dict[str, Any]:
    reference_eval = kwargs["reference_eval"]
    oracle_eval = kwargs["oracle_eval"]
    probe_eval = kwargs["probe_eval"]
    eval_previous_class = kwargs["eval_previous_class"]
    eval_labels = kwargs["eval_labels"]
    stable = previous_same_mask(eval_previous_class, eval_labels)

    def deltas(evaluation: dict[str, Any]) -> dict[str, float]:
        per = evaluation["per_parcel"]
        ref_per = reference_eval["per_parcel"]
        return {
            "aucst_delta": float(per["aucst"].mean() - ref_per["aucst"].mean()),
            "early_aucst_delta": float(per["early_aucst"].mean() - ref_per["early_aucst"].mean()),
            "wrong_delta": float(per["mean_wrong"].mean() - ref_per["mean_wrong"].mean()),
            "early_wrong_delta": float(per["early_wrong"].mean() - ref_per["early_wrong"].mean()),
            "stable_aucst_delta": float(per["aucst"][stable].mean() - ref_per["aucst"][stable].mean()),
            "stable_early_aucst_delta": float(
                per["early_aucst"][stable].mean() - ref_per["early_aucst"][stable].mean()
            ),
        }

    oracle_deltas = deltas(oracle_eval)
    probe_deltas = deltas(probe_eval)
    denom = oracle_deltas["aucst_delta"]
    oracle_recovery = float(probe_deltas["aucst_delta"] / denom) if abs(denom) > 1e-9 else 0.0
    early_gain_fraction = (
        (EARLY_HORIZON * probe_deltas["early_aucst_delta"]) / (FULL_HORIZON * denom)
        if abs(denom) > 1e-9 else 0.0
    )

    # Per-stratum (same / differs / unknown) ΔAUCST for oracle and probe.
    ref_per = reference_eval["per_parcel"]
    strata = {
        "previous_same": previous_same_mask(eval_previous_class, eval_labels),
        "previous_differs": (eval_previous_class > 0) & (eval_previous_class != eval_labels + 1),
        "previous_unknown": eval_previous_class == 0,
    }
    stratified = {}
    for name, mask in strata.items():
        if mask.sum() == 0:
            continue
        stratified[name] = {
            "n": int(mask.sum()),
            "oracle_aucst_delta": float(
                oracle_eval["per_parcel"]["aucst"][mask].mean() - ref_per["aucst"][mask].mean()
            ),
            "probe_aucst_delta": float(
                probe_eval["per_parcel"]["aucst"][mask].mean() - ref_per["aucst"][mask].mean()
            ),
        }

    # Paired parcel bootstrap CIs on the overall evaluation ΔAUCST (single seed:
    # resample parcels, not seeds).
    def paired_ci(candidate_per_parcel: np.ndarray) -> dict[str, float]:
        diff = candidate_per_parcel - ref_per["aucst"]
        mean, low, high = _paired_bootstrap_mean_ci(diff, n_bootstrap=2000, seed=FOLD_SEED)
        return {"mean": mean, "ci95_low": low, "ci95_high": high}

    bootstrap_ci = {
        "oracle_aucst_delta": paired_ci(oracle_eval["per_parcel"]["aucst"]),
        "probe_aucst_delta": paired_ci(probe_eval["per_parcel"]["aucst"]),
    }
    gate = _evaluate_gate(
        oracle_deltas=oracle_deltas,
        probe_deltas=probe_deltas,
        oracle_recovery=oracle_recovery,
        early_gain_fraction=early_gain_fraction,
        stable_false_release=float(probe_eval["released"][stable].mean()),
    )
    return {
        "experiment": "Direction A N0a actionability probe (seed6, cache-only)",
        "claim_status": "development_screen_not_a_method",
        "feature_names": list(FEATURE_NAMES),
        "theta_oracle": kwargs["theta_oracle"],
        "theta_frontier": kwargs["theta_frontier"],
        "release_threshold": kwargs["release_threshold"],
        "release_reason": kwargs["release_reason"],
        "routed_by_threshold_selection": kwargs["metrics_by_threshold"],
        "reference_aggregate": reference_eval["aggregate"],
        "oracle_aggregate": oracle_eval["aggregate"],
        "probe_aggregate": probe_eval["aggregate"],
        "oracle_deltas": oracle_deltas,
        "probe_deltas": probe_deltas,
        "stratified_deltas": stratified,
        "bootstrap_ci": bootstrap_ci,
        "oracle_recovery_fraction": oracle_recovery,
        "early_gain_fraction": early_gain_fraction,
        "oof_auc": kwargs["oof_auc"],
        "oof_auprc": kwargs["oof_auprc"],
        "oof_prevalence": kwargs["oof_prevalence"],
        "release_event_rate": float(oracle_eval["released"].mean()),
        "stable_false_release_rate": float(probe_eval["released"][stable].mean()),
        "gate": gate,
        "sanity_reproduction": kwargs["sanity"],
        "provenance": kwargs["provenance"],
    }


def _evaluate_gate(
    *, oracle_deltas: dict[str, float], probe_deltas: dict[str, float],
    oracle_recovery: float, early_gain_fraction: float, stable_false_release: float,
) -> dict[str, Any]:
    g1 = (
        oracle_deltas["aucst_delta"] >= G1_ORACLE_AUCST
        and oracle_deltas["wrong_delta"] <= G1_ORACLE_WRONG
    )
    g2 = oracle_recovery >= G2_RECOVERY_FRACTION and probe_deltas["aucst_delta"] >= G2_PROBE_AUCST
    g3 = (
        oracle_deltas["stable_aucst_delta"] >= G3_STABLE_AUCST
        and oracle_deltas["wrong_delta"] <= G1_ORACLE_WRONG
        and stable_false_release <= G3_FALSE_RELEASE
    )
    g5 = (
        oracle_deltas["early_aucst_delta"] > 0
        and oracle_deltas["early_wrong_delta"] <= G1_ORACLE_WRONG
        and oracle_deltas["stable_early_aucst_delta"] >= G3_STABLE_AUCST
        and early_gain_fraction >= G5_EARLY_GAIN_FRACTION
    )
    n0a_pass = bool(g1 and g2 and g3 and g5)
    if not g1:
        branch = "TERMINATE_current_only_expert_route"
    elif not g2:
        branch = "PIVOT_B_probe_unlearnable"
    elif n0a_pass:
        branch = "PROCEED_TO_N0B_multi_seed"
    else:
        branch = "N0A_FAIL_NO_PROCEED"
    return {
        "G1_oracle": g1, "G2_learnability": g2, "G3_safety": g3,
        "G4_stability": "N/A_seed6_only", "G5_timing": g5,
        "G6_n3_data": "FAIL/BLOCKED",
        "n0a_pass": n0a_pass,
        "decision_branch": branch,
        "paused_at_n3_data_gate": bool(n0a_pass),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="two_year/static/risk080 run dir")
    parser.add_argument("--release-dir", type=Path, required=True,
                        help="current_year/none/risk080 run dir")
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parcel-ids", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--commit-hash", default=None,
                        help="explicit code commit (remote has no .git)")
    args = parser.parse_args()
    result = run_n0a(
        args.reference_dir, args.release_dir, args.context_root, args.tree_artifact,
        args.output, device=args.device, parcel_ids_path=args.parcel_ids,
        commit_hash=args.commit_hash,
    )
    print(json.dumps(result["gate"], indent=2))


if __name__ == "__main__":
    main()
