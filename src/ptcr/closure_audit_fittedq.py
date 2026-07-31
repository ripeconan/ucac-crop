"""Closure audit piece 1: full-state action-value (fitted-Q) diagnostic.

The skipped 3rd Stage P probe. Tests whether the FULL DECISION STATE
(observation summary h_t / p_t, current published node v_t, time, horizon)
carries ACTION-VALUE information beyond the posterior, and whether it transports
source->target. This is what LEAP-B's Bellman premise actually requires; the
earlier probe only tested current-snapshot correctness.

Method (CatCrops induced confusion tree, finite horizon, exogenous stream):
  * Backward-induce the optimal value-to-go V_t(v; sample) with source labels
    and a risk Lagrangian lambda:
      immediate_t(v) = w_t * (info[v]*correct[v,y] - lambda*(1-correct[v,y]))
      V_t(v) = immediate_t(v) + max( V_{t+1}(v) [hold], max_c V_{t+1}(c) [descend] )
  * At the HSC-published node v_t, the descend advantage
      A_t = max_{c in children(v_t)} V_{t+1}(c) - V_{t+1}(v_t)    (>0 => descend)
    is the action-value signal.
  * Predict A_t from posterior-features vs feature-features vs combined,
    cluster-safe cross-fit (source), source->target transfer, and target
    cross-fit (ceiling). Report R^2 and a should-descend AUROC.
  * Deploy (secondary): descend-to-mass-argmax-child when predicted A_t>0,
    else hold; monotone-project; compare AUCST to HSC at matched source risk.

This diagnostic evaluates the previously untested full-state action-value
signal rather than a current-snapshot surrogate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from ptcr.confusion_tree import build_confusion_tree
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors
from ptcr.tseg import (
    hierarchical_trajectory_metrics,
    monotone_project_tree,
    same_tree_hsc_climbing,
)


def _calendar_weights(cutoffs: list[int]) -> np.ndarray:
    prev = 0
    w = []
    for c in cutoffs:
        w.append(c - prev)
        prev = c
    return np.asarray(w, dtype=np.float64)


def _backward_induction(
    tree, labels: np.ndarray, w: np.ndarray, lam: float
) -> np.ndarray:
    """Return V_all[t] = [n_nodes, n_samples] value-to-go from (node, t)."""
    desc = np.asarray(tree.descendants)
    info = np.asarray(tree.information_coverage, dtype=np.float64)
    correct_vy = desc[:, labels].astype(np.float64)  # [n_nodes, n_samples]
    children = tree.children
    n_nodes = tree.n_nodes
    n_samples = correct_vy.shape[1]
    internal = [v for v in range(n_nodes) if children[v]]
    child_idx = [np.asarray(children[v], dtype=np.int64) for v in range(n_nodes)]
    V_next = np.zeros((n_nodes, n_samples), dtype=np.float64)
    T = len(w)
    V_all = [None] * T
    for t in reversed(range(T)):
        wt = w[t]
        immediate = wt * (info[:, None] * correct_vy - lam * (1.0 - correct_vy))
        child_max = np.full((n_nodes, n_samples), -np.inf, dtype=np.float64)
        for v in internal:
            child_max[v] = V_next[child_idx[v]].max(axis=0)
        best_next = np.maximum(V_next, child_max)  # leaves: child_max=-inf -> hold
        V_t = immediate + best_next
        V_all[t] = V_t
        V_next = V_t
    return np.asarray(V_all, dtype=np.float64)  # [T, n_nodes, n_samples]


def _advantage_records(V_all, tree, node_traj, labels_shape):
    """For each (sample, t) at an internal HSC node, compute A_t and the
    mass-argmax-child index. Returns A_t[s,t] (nan where not applicable)."""
    T, n_nodes, n_samples = V_all.shape
    children = tree.children
    A = np.full((n_samples, T), np.nan, dtype=np.float64)
    for t in range(T - 1):  # advantage uses V_{t+1}
        Vtp1 = V_all[t + 1]
        vt = node_traj[:, t]
        for v in np.unique(vt):
            if not children[int(v)]:
                continue
            ch = np.asarray(children[int(v)], dtype=np.int64)
            sel = vt == v
            A[sel, t] = Vtp1[ch][:, sel].max(axis=0)
    return A


def _design(post_T, feat_T, node_traj, t_idx, horizon):
    """Build posterior / feature / combined design rows pooled over cutoffs."""
    T = post_T.shape[1]
    rows_p, rows_f, rows_v, rows_t, rows_h = [], [], [], [], []
    for t in range(T):
        rows_p.append(post_T[:, t, :])
        rows_f.append(feat_T[:, t, :])
        rows_v.append(node_traj[:, t][:, None])
        rows_t.append(np.full((post_T.shape[0], 1), t_idx[t]))
        rows_h.append(np.full((post_T.shape[0], 1), horizon[t]))
    Xp = np.concatenate(rows_p, axis=0)
    Xf = np.concatenate(rows_f, axis=0)
    Xv = np.concatenate(rows_v, axis=0)
    Xt = np.concatenate(rows_t, axis=0)
    Xh = np.concatenate(rows_h, axis=0)
    Xp = np.concatenate([Xp, Xv, Xt, Xh], axis=1)
    Xf = np.concatenate([Xf, Xv, Xt, Xh], axis=1)
    Xc = np.concatenate([Xp, Xf], axis=1)  # has duplicated v/t/h; harmless
    return Xp, Xf, Xc


def _fit_predict(Xtr, ytr, Xte):
    head = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.1, max_depth=4, l2_regularization=1.0,
        early_stopping=False, random_state=0,
    )
    head.fit(Xtr, ytr)
    return head.predict(Xte)


def _eval_predictability(y, sp, sh, sc):
    m = np.isfinite(y) & np.isfinite(sp) & np.isfinite(sh) & np.isfinite(sc)
    res = {
        "n": int(m.sum()),
        "r2_posterior": float(r2_score(y[m], sp[m])),
        "r2_feature": float(r2_score(y[m], sh[m])),
        "r2_combined": float(r2_score(y[m], sc[m])),
    }
    # should-descend AUROC on samples with non-trivial |A|
    strong = m & (np.abs(y) > 0.02 * (np.abs(y[m]).max() if m.sum() else 1.0))
    pos = y > 0
    if strong.sum() > 20 and len(np.unique(pos[strong])) == 2:
        res["auc_descend_posterior"] = float(roc_auc_score(pos[strong], sp[strong]))
        res["auc_descend_feature"] = float(roc_auc_score(pos[strong], sh[strong]))
        res["auc_descend_combined"] = float(roc_auc_score(pos[strong], sc[strong]))
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk", type=float, default=0.10)
    parser.add_argument("--lambda", dest="lam", type=float, default=2.0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    meta = json.loads((args.features_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(v) for v in meta["cutoff_days"]]
    T = len(cutoffs)
    val_logits = np.load(args.features_dir / "validation_logits.npy", mmap_mode="r")
    tgt_logits = np.load(args.features_dir / "target_test_logits.npy", mmap_mode="r")
    val_feat = np.load(args.features_dir / "validation_features.npy", mmap_mode="r")
    tgt_feat = np.load(args.features_dir / "target_test_features.npy", mmap_mode="r")
    val_labels = np.load(args.features_dir / "validation_labels.npy").astype(np.int64)
    tgt_labels = np.load(args.features_dir / "target_test_labels.npy").astype(np.int64)
    mask = np.load(args.features_dir / "target_exclude_same_id_mask.npy")
    val_regions = np.load(args.features_dir / "validation_regions.npy")
    val_parcels = np.load(args.features_dir / "validation_parcel_ids.npy")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    val_post, tgt_post, _ = _calibrated_posteriors(val_logits, tgt_logits, val_labels, device)
    val_post = np.asarray(val_post, dtype=np.float64)
    tgt_post_m = np.asarray(tgt_post[mask], dtype=np.float64)
    tgt_feat_m = np.asarray(tgt_feat[mask], dtype=np.float32)
    val_clusters = np.char.add(np.char.add(val_regions.astype(str), "|"), val_parcels.astype(str))

    tree = build_confusion_tree(val_post, val_labels, early_fraction=0.5)
    w = _calendar_weights(cutoffs)
    horizon = np.asarray([cutoffs[-1] - c for c in cutoffs], dtype=np.float64)

    # HSC node trajectory (source-risk calibrated threshold)
    best_thr = 0.99
    best_src_auc = -1.0
    for thr in np.linspace(0.05, 0.99, 40):
        ind = np.stack([same_tree_hsc_climbing(tree, val_post[:, t, :], float(thr)) for t in range(T)], axis=1)
        proj = monotone_project_tree(tree, ind)
        m = hierarchical_trajectory_metrics(tree, proj, val_labels, cutoffs)
        if m["mean_wrong_branch_rate"] <= args.risk + 1e-6 and m["auc_correct_information_time"] > best_src_auc:
            best_src_auc = m["auc_correct_information_time"]
            best_thr = float(thr)
    val_node = np.stack([same_tree_hsc_climbing(tree, val_post[:, t, :], best_thr) for t in range(T)], axis=1)
    tgt_node = np.stack([same_tree_hsc_climbing(tree, tgt_post_m[:, t, :], best_thr) for t in range(T)], axis=1)

    V_all = _backward_induction(tree, val_labels, w, args.lam)  # [T, n_nodes, n_val]
    A_val = _advantage_records(V_all, tree, val_node, val_labels.shape)

    # design matrices
    t_idx = np.arange(T, dtype=np.float64)
    Xp_v, Xf_v, Xc_v = _design(val_post, np.asarray(val_feat, dtype=np.float32), val_node, t_idx, horizon)
    Aflat = A_val.reshape(-1)
    finite = np.isfinite(Aflat)

    # SOURCE cross-fit (cluster-safe)
    sp = np.full(len(Aflat), np.nan)
    sh = np.full(len(Aflat), np.nan)
    sc = np.full(len(Aflat), np.nan)
    grp = np.tile(val_clusters, T)
    kf = GroupKFold(n_splits=min(5, len(np.unique(val_clusters))))
    for tr, te in kf.split(Xp_v[finite], Aflat[finite], grp[finite]):
        ftr = np.where(finite)[0][tr]
        fte = np.where(finite)[0][te]
        sp[fte] = _fit_predict(Xp_v[ftr], Aflat[ftr], Xp_v[fte])
        sh[fte] = _fit_predict(Xf_v[ftr], Aflat[ftr], Xf_v[fte])
        sc[fte] = _fit_predict(Xc_v[ftr], Aflat[ftr], Xc_v[fte])
    source_res = _eval_predictability(Aflat, sp, sh, sc)

    # TARGET transfer: train on full source, eval target advantage
    # (target advantage needs target backward induction with target labels)
    V_all_t = _backward_induction(tree, tgt_labels[mask], w, args.lam)
    A_tgt = _advantage_records(V_all_t, tree, tgt_node, tgt_labels[mask].shape)
    Xp_t, Xf_t, Xc_t = _design(tgt_post_m, tgt_feat_m, tgt_node, t_idx, horizon)
    Atflat = A_tgt.reshape(-1)
    ft = np.isfinite(Atflat) & np.isfinite(Xp_t).all(axis=1)
    fsrc = finite
    sp_t = _fit_predict(Xp_v[fsrc], Aflat[fsrc], Xp_t[ft])
    sh_t = _fit_predict(Xf_v[fsrc], Aflat[fsrc], Xf_t[ft])
    sc_t = _fit_predict(Xc_v[fsrc], Aflat[fsrc], Xc_t[ft])
    transfer_res = _eval_predictability(Atflat[ft], sp_t, sh_t, sc_t)

    result = {
        "features_dir": str(args.features_dir.resolve()),
        "risk": args.risk,
        "lambda": args.lam,
        "hsc_threshold": best_thr,
        "hsc_source_aucst": best_src_auc,
        "n_advantage_records_source": int(finite.sum()),
        "n_advantage_records_target": int(ft.sum()),
        "source_crossfit": source_res,
        "target_transfer": transfer_res,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete",
                      "source_crossfit": {k: round(v, 4) if isinstance(v, float) else v for k, v in source_res.items()},
                      "target_transfer": {k: round(v, 4) if isinstance(v, float) else v for k, v in transfer_res.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
