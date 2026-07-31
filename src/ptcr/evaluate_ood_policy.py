"""Euro OOD-aware risk-control policy: does the OOD signal translate to AUCST?

Compares, on EuroCropsML LV->EE (extreme shift), the AUCST of:
  * HSC-projected baseline (mass-threshold climbing + global monotone projection,
    source-risk calibrated); and
  * an OOD-aware policy: at each cutoff, climb with threshold theta_in on
    NON-OOD samples and publish ROOT on OOD samples, then the SAME global
    monotone projection (so the only difference vs HSC is the OOD gating).

tau is a FIXED source quantile of the OOD score (swept), NOT selected by source
AUCST: on source the OOD zone is in-distribution, so source-AUCST selection would
collapse to HSC. theta_in is source-risk calibrated. The lever shows up only on
target, so we report the target AUCST as a function of tau.

This is a characterization (Euro has no parcel file -> no cluster bootstrap), not
a main-method GO pass (CatCrops has no OOD lever -> no Cat gap -> fails the
two-dataset GO regardless).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ptcr.evaluate_firmbound_gp import _calibrated_posteriors
from ptcr.hsc import HcatHierarchy
from ptcr.stage_p_ood_probe import _ood_per_cutoff
from ptcr.tseg import hierarchical_trajectory_metrics, monotone_project_tree

THETA_GRID = np.linspace(0.05, 0.99, 40)
TAU_QUANTILES = (0.5, 0.7, 0.9, 0.95)
BACKOFF_CAPS = (0, 1, 2, 3)  # OOD samples publish no deeper than this depth (0=ROOT)


def _depths_from_parent(parent: np.ndarray) -> np.ndarray:
    depth = np.zeros(len(parent), dtype=np.int32)
    for _ in range(len(parent)):
        updated = depth[parent] + 1
        updated[0] = 0
        if np.array_equal(updated, depth):
            break
        depth = updated
    return depth


def _cap_lookup(parent: np.ndarray, depths: np.ndarray, cap: int) -> np.ndarray:
    """For each node, the ancestor at depth <= cap (walk up until shallow enough)."""
    out = np.arange(len(parent), dtype=np.int32)
    d = np.asarray(depths).astype(np.int32)
    cur_depth = d.copy()
    while (cur_depth > cap).any():
        too_deep = cur_depth > cap
        out[too_deep] = parent[out[too_deep]]
        cur_depth = d[out]
    return out


def _climb_batch(tree: HcatHierarchy, post_t: np.ndarray, thr: float) -> np.ndarray:
    return np.asarray(tree.climbing(post_t, thr), dtype=np.int32)


def _independent_trajectory(tree: HcatHierarchy, post_T: np.ndarray, thr: float) -> np.ndarray:
    return np.stack([_climb_batch(tree, post_T[:, t, :], float(thr)) for t in range(post_T.shape[1])], axis=1)


def _ood_aware_trajectory(
    tree: HcatHierarchy, post_T: np.ndarray, thr: float, ood_T: np.ndarray,
    tau: float, cap_lookup: np.ndarray,
) -> np.ndarray:
    """Ancestor-backoff: non-OOD cutoffs climb with theta_in; OOD cutoffs
    publish the ancestor of the climbed node at depth <= cap (cap_lookup maps
    each node to that ancestor). cap=0 -> ROOT (prior behaviour); higher caps
    preserve correct-ancestor information instead of destroying it."""
    n_t = post_T.shape[1]
    traj = np.empty((post_T.shape[0], n_t), dtype=np.int32)
    for t in range(n_t):
        nodes = _climb_batch(tree, post_T[:, t, :], float(thr))
        nonood = ood_T[:, t] <= tau
        backed = cap_lookup[nodes]
        traj[:, t] = np.where(nonood, nodes, backed)
    return traj


def _select_theta(
    tree: HcatHierarchy,
    post_T: np.ndarray,
    labels: np.ndarray,
    cutoffs: list[int],
    risk: float,
    *,
    ood_T: np.ndarray | None = None,
    tau: float | None = None,
    cap_lookup: np.ndarray | None = None,
) -> tuple[float, dict]:
    best_thr, best = 0.99, None
    for thr in THETA_GRID:
        if ood_T is None:
            ind = _independent_trajectory(tree, post_T, thr)
        else:
            ind = _ood_aware_trajectory(tree, post_T, thr, ood_T, tau, cap_lookup)
        proj = monotone_project_tree(tree, ind)
        m = hierarchical_trajectory_metrics(tree, proj, labels, cutoffs)
        if m["mean_wrong_branch_rate"] <= risk + 1e-6 and m["auc_correct_information_time"] > (best["auc"] if best else -1):
            best = {"auc": m["auc_correct_information_time"], "thr": float(thr), "wrong": m["mean_wrong_branch_rate"]}
            best_thr = float(thr)
    return best_thr, best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk", type=float, default=0.10)
    parser.add_argument("--ood", choices=["cc_negll", "global_maha"], default="cc_negll")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    meta = json.loads((args.features_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(v) for v in meta["cutoff_days"]]
    classes = tuple(str(c) for c in meta["classes"])
    val_logits = np.load(args.features_dir / "validation_logits.npy", mmap_mode="r")
    tgt_logits = np.load(args.features_dir / "target_test_logits.npy", mmap_mode="r")
    val_feat = np.load(args.features_dir / "validation_features.npy", mmap_mode="r")
    tgt_feat = np.load(args.features_dir / "target_test_features.npy", mmap_mode="r")
    val_labels = np.load(args.features_dir / "validation_labels.npy")
    tgt_labels = np.load(args.features_dir / "target_test_labels.npy")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    val_post, tgt_post, _ = _calibrated_posteriors(val_logits, tgt_logits, val_labels, device)
    val_post = np.asarray(val_post, dtype=np.float64)
    tgt_post = np.asarray(tgt_post, dtype=np.float64)

    tree = HcatHierarchy.from_classes(classes)
    # True root = the node whose descendant set covers every class.  (Do NOT use
    # climbing at an unreachable threshold: HcatHierarchy.climbing returns the
    # deepest leaf when no node clears theta, not the root.)
    _desc = np.asarray(tree.descendants)
    root = int(np.argmax(_desc.sum(axis=1)))

    # OOD scores (source-fit, unsupervised), per cutoff, on val and target
    val_ood_all = _ood_per_cutoff(np.asarray(val_feat, dtype=np.float32), val_labels.astype(np.int64), np.asarray(val_feat, dtype=np.float32))
    tgt_ood_all = _ood_per_cutoff(np.asarray(val_feat, dtype=np.float32), val_labels.astype(np.int64), np.asarray(tgt_feat, dtype=np.float32))
    val_ood = val_ood_all[args.ood]
    tgt_ood = tgt_ood_all[args.ood]

    # HSC-projected baseline (theta source-risk calibrated, full validation)
    hsc_thr, hsc_calib = _select_theta(tree, val_post, val_labels, cutoffs, args.risk)
    hsc_ind = _independent_trajectory(tree, tgt_post, hsc_thr)
    hsc_proj = monotone_project_tree(tree, hsc_ind)
    hsc_m = hierarchical_trajectory_metrics(tree, hsc_proj, tgt_labels, cutoffs)

    result = {
        "features_dir": str(args.features_dir.resolve()),
        "risk": args.risk,
        "ood_method": args.ood,
        "hsc": {
            "theta": hsc_thr,
            "source_aucst": hsc_calib["auc"] if hsc_calib else None,
            "target_aucst": hsc_m["auc_correct_information_time"],
            "target_wrong": hsc_m["mean_wrong_branch_rate"],
        },
        "ood_aware": {},
    }

    parent = np.asarray(tree.parent, dtype=np.int64).copy()
    parent[0] = 0  # root self-loop for safe walk-up
    depths = _depths_from_parent(parent)
    hsc_specificity = float(hsc_m["mean_final_info"])

    for cap in BACKOFF_CAPS:
        cap_lookup = _cap_lookup(parent, depths, cap)
        for q in TAU_QUANTILES:
            tau = float(np.quantile(val_ood.reshape(-1), q))
            theta_in, calib = _select_theta(
                tree, val_post, val_labels, cutoffs, args.risk,
                ood_T=val_ood, tau=tau, cap_lookup=cap_lookup,
            )
            ind = _ood_aware_trajectory(tree, tgt_post, theta_in, tgt_ood, tau, cap_lookup)
            proj = monotone_project_tree(tree, ind)
            m = hierarchical_trajectory_metrics(tree, proj, tgt_labels, cutoffs)
            key = f"cap{cap}_q{q}"
            result["ood_aware"][key] = {
                "backoff_cap": cap,
                "tau_quantile": q,
                "tau": tau,
                "theta_in": theta_in,
                "source_aucst": calib["auc"] if calib else None,
                "target_aucst": m["auc_correct_information_time"],
                "target_wrong": m["mean_wrong_branch_rate"],
                "target_specificity": float(m["mean_final_info"]),
                "target_illegal_jump": m["illegal_jump_rate"],
                "delta_aucst_vs_hsc": m["auc_correct_information_time"] - hsc_m["auc_correct_information_time"],
                "rel_aucst_vs_hsc": (m["auc_correct_information_time"] - hsc_m["auc_correct_information_time"]) / max(abs(hsc_m["auc_correct_information_time"]), 1e-12),
                "rel_wrong_vs_hsc": (m["mean_wrong_branch_rate"] - hsc_m["mean_wrong_branch_rate"]) / max(hsc_m["mean_wrong_branch_rate"], 1e-12),
            }

    # alternative-GO scan: matched-specificity wrong-branch reduction ~20% (task spec §7)
    alt_go_hits = [
        k for k, v in result["ood_aware"].items()
        if v["target_specificity"] >= hsc_specificity - 1e-6
        and v["rel_wrong_vs_hsc"] <= -0.20
    ]
    result["hsc"]["target_specificity"] = hsc_specificity
    result["alternative_go_matched_specificity_wrong_down_20pct"] = alt_go_hits
    result["best_aucst_config"] = max(result["ood_aware"].items(), key=lambda kv: kv[1]["target_aucst"])[0]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    best = result["ood_aware"][result["best_aucst_config"]]
    print(json.dumps({
        "status": "complete",
        "hsc": {"aucst": round(hsc_m["auc_correct_information_time"], 4), "wrong": round(hsc_m["mean_wrong_branch_rate"], 4), "spec": round(hsc_specificity, 4)},
        "best_aucst_ood": {"cfg": result["best_aucst_config"], "aucst": round(best["target_aucst"], 4), "wrong": round(best["target_wrong"], 4), "rel_aucst%": round(100 * best["rel_aucst_vs_hsc"], 2), "rel_wrong%": round(100 * best["rel_wrong_vs_hsc"], 2)},
        "alt_go_wrong_down_20pct_at_matched_spec": alt_go_hits,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
