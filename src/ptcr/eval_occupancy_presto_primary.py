"""Evaluate occupancy policy on heldout with the SOURCE-SELECTED operating point.

The heldout primary must use the (epoch, bias) chosen on source calibration,
deployed as-is. The
previous report re-swept bias on heldout labels and picked the safest point
(`bias=4`), which is a target-oracle diagnostic, not a source-only deployment.

This script:
* recovers the single source-cal-selected (epoch, bias) from epochs.jsonl
  (max AUCST among feasible cal points, wrong<=0.10);
* deploys that exact bias on heldout, plus the source-selected HSC theta;
* computes per-parcel AUCST and mean-wrong for policy and HSC;
* runs paired parcel bootstrap: ΔAUCST CI, risk-diff CI, and one-sided 95%
  upper bounds on each method's risk.
The heldout full bias sweep is re-emitted as SECONDARY oracle frontier only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ptcr.hsc import HcatHierarchy
from ptcr.models import PrestoCropClassifier
from ptcr.presto_data import PackedPrestoDataset
from ptcr.tseg import monotone_project_tree, same_tree_hsc_climbing
from ptcr.train_occupancy_policy_presto import (
    MONTH_ENDS,
    N_CUTOFFS,
    OccupancyPolicy,
    PrestoFeatureExtractor,
    _autocast,
    _month_prefix_mask,
    build_lv_region_scenario,
)

RISK_TARGET = 0.10


def _per_parcel_aucst_wrong(hierarchy: HcatHierarchy, traj: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    desc = np.asarray(hierarchy.descendants)
    info = np.asarray(hierarchy.information_coverage)
    n, T = traj.shape
    cspec = np.zeros((n, T), dtype=np.float64)
    wrong = np.zeros((n, T), dtype=np.float64)
    for t in range(T):
        sel = traj[:, t]
        correct = desc[sel, labels]
        cspec[:, t] = correct * info[sel]
        wrong[:, t] = 1.0 - correct
    x = np.array([0, *MONTH_ENDS], dtype=np.float64)
    xw = np.diff(x)
    aucst = np.zeros(n, dtype=np.float64)
    prev = np.zeros(n, dtype=np.float64)
    for t in range(T):
        aucst += xw[t] * (prev + cspec[:, t]) * 0.5
        prev = cspec[:, t]
    aucst /= x[-1]
    return aucst, wrong.mean(axis=1)


def _hard_traj_from_logits(plogits: np.ndarray, info: np.ndarray, sub_mask: np.ndarray, bias: float) -> np.ndarray:
    """plogits [N,T,V] (publish_logits); descend by bias*info under reach mask."""
    n, T, V = plogits.shape
    eye = np.eye(V)
    node = np.zeros(n, dtype=np.int64)
    traj = np.empty((n, T), dtype=np.int32)
    for t in range(T):
        lg = plogits[:, t, :] - bias * info[None, :]
        reach = eye[node] @ sub_mask  # [N,V]: descendants-or-self of current node
        lg = np.where(reach >= 0.5, lg, -1e9)
        node = lg.argmax(axis=1)
        traj[:, t] = node
    return traj


def _paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)), float(d.mean())


def _risk_upper(x: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05) -> float:
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 1 - alpha))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--occ-run", type=Path, required=True)
    parser.add_argument("--region-split-json", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True,
                        help="A2 baseline run dir (for eurocrops source paths in config)")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    occ_cfg = json.loads((args.occ_run / "config.json").read_text(encoding="utf-8"))
    classes = tuple(occ_cfg["classes"])
    hsc_theta = float(occ_cfg["hsc_theta"])

    # source-selected (epoch, bias): max AUCST among feasible (wrong<=0.10) cal points
    best = None
    with (args.occ_run / "epochs.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for v in r["cal_hard"]:
                b = v.get("bias")
                if isinstance(b, (int, float)) and float(v["mean_wrong"]) <= RISK_TARGET + 1e-9:
                    if best is None or float(v["aucst"]) > best[3]:
                        best = (int(r["epoch"]), float(b), float(v["mean_wrong"]), float(v["aucst"]))
    assert best is not None, "no feasible source-cal point"
    sel_epoch, sel_bias, sel_cal_wrong, sel_cal_aucst = best
    print(json.dumps({"source_selected": {"epoch": sel_epoch, "bias": sel_bias,
                                          "cal_aucst": sel_cal_aucst, "cal_wrong": sel_cal_wrong,
                                          "hsc_theta": hsc_theta}}), flush=True)

    base_cfg = json.loads((args.baseline_run / "config.json").read_text(encoding="utf-8"))
    classifier = PrestoCropClassifier(
        len(classes), Path(base_cfg["eurocrops_ssl_source"]), Path(base_cfg["eurocropsml_source"]),
        Path(base_cfg["pretrained_weights"]), freeze_encoder=False,
    ).to(device)
    occ_ckpt = torch.load(args.occ_run / "best.pt", map_location=device, weights_only=True)
    classifier.load_state_dict(occ_ckpt["classifier"])
    extractor = PrestoFeatureExtractor(classifier).to(device)
    hierarchy = HcatHierarchy.from_classes(classes)
    policy = OccupancyPolicy(hierarchy, int(occ_cfg.get("d_model", 128))).to(device)
    policy.load_state_dict(occ_ckpt["policy"])
    policy.eval()
    extractor.m.eval()

    scenario = build_lv_region_scenario(args.region_split_json, classes)
    ds = PackedPrestoDataset(
        args.packed_root, scenario.heldout_files, classes, Path(base_cfg["presto_cache_root"])
    )
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    info_np = np.asarray(hierarchy.information_coverage, dtype=np.float64)
    sub_np = np.asarray(policy.subtree_mask.cpu(), dtype=np.float64)
    post_chunks: list[np.ndarray] = []
    plog_chunks: list[np.ndarray] = []
    labels_acc: list[np.ndarray] = []
    for inputs, mask, centers, lbl in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        per_post, per_log = [], []
        for t in range(N_CUTOFFS):
            masked = _month_prefix_mask(mask, t)
            with _autocast(device):
                h_t = extractor(inputs, masked, centers)
            post = torch.softmax(policy.leaf_head(h_t).float(), dim=1).cpu().numpy()
            per_post.append(post)
            per_log.append(policy.publish_logits(h_t).float().cpu().numpy())
        post_chunks.append(np.stack(per_post, axis=1))
        plog_chunks.append(np.stack(per_log, axis=1))
        labels_acc.append(lbl.numpy())
    post = np.concatenate(post_chunks, axis=0)          # [N,T,C]
    plog = np.concatenate(plog_chunks, axis=0)          # [N,T,V]
    labels = np.concatenate(labels_acc, axis=0).astype(np.int64)

    # policy primary trajectory at SOURCE-selected bias
    policy_traj = _hard_traj_from_logits(plog, info_np, sub_np, sel_bias)
    # HSC primary trajectory at SOURCE-selected theta (causal projected)
    hsc_nodes = np.stack([same_tree_hsc_climbing(hierarchy, post[:, t, :], hsc_theta) for t in range(N_CUTOFFS)], axis=1)
    hsc_traj = monotone_project_tree(hierarchy, hsc_nodes)

    p_aucst_all, p_wrong_all = _per_parcel_aucst_wrong(hierarchy, policy_traj, labels)
    h_aucst_all, h_wrong_all = _per_parcel_aucst_wrong(hierarchy, hsc_traj, labels)

    # primary: only source-supported parcels (label in source train classes);
    # Held-out-only novel classes are excluded from the primary estimand.
    from ptcr.hcat import parse_parcel_filename
    source_hcats = {parse_parcel_filename(f).hcat for f in scenario.train_files}
    source_class_idx = [i for i, c in enumerate(classes) if c in source_hcats]
    source_supported = np.isin(labels, source_class_idx)
    p_aucst, p_wrong = p_aucst_all[source_supported], p_wrong_all[source_supported]
    h_aucst, h_wrong = h_aucst_all[source_supported], h_wrong_all[source_supported]

    dA_lo, dA_hi, dA_mean = _paired_diff_ci(p_aucst, h_aucst, args.n_bootstrap, seed=0)
    dR_lo, dR_hi, dR_mean = _paired_diff_ci(p_wrong, h_wrong, args.n_bootstrap, seed=1)
    p_risk_upper = _risk_upper(p_wrong, args.n_bootstrap, seed=2)
    h_risk_upper = _risk_upper(h_wrong, args.n_bootstrap, seed=3)

    rel = float(p_aucst.mean() / h_aucst.mean() - 1.0) if h_aucst.mean() > 0 else None
    payload = {
        "step": "heldout_primary_source_selected",
        "heldout_region": scenario.heldout_region,
        "n_heldout": int(len(scenario.heldout_files)),
        "n_primary_source_supported": int(source_supported.sum()),
        "n_excluded_novel_class": int((~source_supported).sum()),
        "source_selected": {"epoch": sel_epoch, "bias": sel_bias,
                            "cal_aucst": sel_cal_aucst, "cal_wrong": sel_cal_wrong},
        "hsc_theta_source": hsc_theta,
        "policy": {"aucst_mean": float(p_aucst.mean()), "wrong_mean": float(p_wrong.mean()),
                   "risk_upper95": p_risk_upper},
        "hsc": {"aucst_mean": float(h_aucst.mean()), "wrong_mean": float(h_wrong.mean()),
                "risk_upper95": h_risk_upper},
        "rel_gain_over_hsc": rel,
        "paired_bootstrap": {
            "delta_aucst": {"mean": dA_mean, "ci95": [dA_lo, dA_hi]},
            "delta_wrong_policy_minus_hsc": {"mean": dR_mean, "ci95": [dR_lo, dR_hi]},
        },
        "go_check_corrected": {
            "policy_risk_le_0p10": float(p_wrong.mean()) <= RISK_TARGET,
            "rel_gain_ge_5pct": rel is not None and rel >= 0.05,
            "delta_aucst_ci_lower_gt_0": dA_lo > 0,
        },
    }
    (args.occ_run / "heldout_primary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
