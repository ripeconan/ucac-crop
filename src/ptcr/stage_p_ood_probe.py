"""Stage P unsupervised OOD probe (LEAP-B last lever).

The supervised Stage P transfer failed: ``h_t -> reliability`` cannot be
learned on source (everything is in-distribution there, so the learned mapping
carries no signal and does not transfer).  An **unsupervised** OOD score is a
different mechanism: it is a *fixed geometric quantity* (distance to the source
manifold) defined only from source features and applied to target — no
label-mapping needs to transfer.  If such a score stratifies target wrongness
*on top of* the posterior's own confidence, there is a deployable
shift-detection lever (abstain / publish-shallower on OOD samples, calibrated
via source quantiles); otherwise the frozen-encoder line is fully closed.

Scores (both source-fit, unsupervised, per cutoff):
  * global squared Mahalanobis to the source feature mean;
  * class-conditional Gaussian log-likelihood (Lee et al. style): the max over
    source classes of ``log N(h|mu_c, Sigma_c) + log pi_c``.

Gate: AUROC(combined=[conf, ood]) for target wrongness strictly exceeds
AUROC(conf) (posterior max-mass) — i.e. OOD carries target-wrongness
information beyond HSC's confidence, which under shift is confidently wrong.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ptcr.evaluate_firmbound_gp import _calibrated_posteriors


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _ood_per_cutoff(
    src_feat: np.ndarray,
    src_labels: np.ndarray,
    tgt_feat: np.ndarray,
) -> dict[str, np.ndarray]:
    """Unsupervised OOD scores per cutoff, fit on source rows only."""
    n_t = src_feat.shape[1]
    n_classes = int(src_labels.max()) + 1
    global_maha = np.empty(tgt_feat.shape[:2], dtype=np.float64)
    cc_negll = np.empty(tgt_feat.shape[:2], dtype=np.float64)  # OOD = higher
    for t in range(n_t):
        s = src_feat[:, t, :].astype(np.float64)
        g = tgt_feat[:, t, :].astype(np.float64)
        mu = s.mean(axis=0)
        cov = np.cov(s, rowvar=False)
        cov = cov + 1e-3 * np.eye(cov.shape[0])
        inv = np.linalg.inv(cov)
        diff = g - mu
        global_maha[:, t] = np.sum((diff @ inv) * diff, axis=1)
        # class-conditional: max_c logN(g|mu_c,Sigma_c)+log pi_c
        logl = np.empty((g.shape[0], n_classes), dtype=np.float64)
        sign, logdet = np.linalg.slogdet(cov)
        for c in range(n_classes):
            sc = s[src_labels == c]
            if len(sc) < 5:
                logl[:, c] = -1e18
                continue
            mu_c = sc.mean(axis=0)
            cov_c = np.cov(sc, rowvar=False) + 1e-3 * np.eye(s.shape[1])
            inv_c = np.linalg.inv(cov_c)
            _, logdet_c = np.linalg.slogdet(cov_c)
            d_c = g - mu_c
            maha_c = np.sum((d_c @ inv_c) * d_c, axis=1)
            logpi = np.log(max(len(sc), 1) / len(s))
            logl[:, c] = -0.5 * maha_c - 0.5 * logdet_c + logpi
        cc_negll[:, t] = -logl.max(axis=1)
    return {"global_maha": global_maha, "cc_negll": cc_negll}


def _evaluate(
    wrong: np.ndarray, conf: np.ndarray, ood: np.ndarray, tt: np.ndarray
) -> dict[str, Any]:
    """AUROC for target wrongness; combined = logistic([conf, ood]) on target
    (information-content test; the OOD score itself is source-fit/unsupervised)."""
    auc_conf = _safe_auc(wrong, -conf)  # conf predicts NOT-wrong
    auc_ood = _safe_auc(wrong, ood)
    X = np.column_stack([conf, ood])
    mask = np.isfinite(X).all(axis=1) & np.isfinite(wrong)
    combo = LogisticRegression(max_iter=1000, C=1.0)
    combo.fit(X[mask], wrong[mask])
    pred = np.full(len(wrong), np.nan)
    pred[mask] = combo.predict_proba(X[mask])[:, 1]
    auc_combo = _safe_auc(wrong[mask], pred[mask])
    per_t = {}
    for t in np.unique(tt):
        m = tt == t
        per_t[int(t)] = {
            "auc_conf": _safe_auc(wrong[m], -conf[m]),
            "auc_ood": _safe_auc(wrong[m], ood[m]),
            "n": int(m.sum()),
            "wrong_rate": float(wrong[m].mean()),
        }
    # Among high-confidence target samples (HSC confident-wrong failure mode):
    # does OOD separate wrong from right?
    hi = conf >= np.nanquantile(conf, 0.75)
    hi &= np.isfinite(ood) & np.isfinite(wrong)
    confident_wrong_rate = float(wrong[hi].mean()) if hi.any() else float("nan")
    auc_ood_in_confident = _safe_auc(wrong[hi], ood[hi]) if hi.any() else float("nan")
    return {
        "auc_conf": auc_conf,
        "auc_ood": auc_ood,
        "auc_combined": auc_combo,
        "delta_combined_minus_conf": auc_combo - auc_conf,
        "delta_ood_minus_conf": auc_ood - auc_conf,
        "per_cutoff": per_t,
        "confident_quartile_wrong_rate": confident_wrong_rate,
        "auc_ood_among_confident": auc_ood_in_confident,
        "n_confident": int(hi.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    meta = json.loads((args.features_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(v) for v in meta["cutoff_days"]]
    val_logits = np.load(args.features_dir / "validation_logits.npy", mmap_mode="r")
    tgt_logits = np.load(args.features_dir / "target_test_logits.npy", mmap_mode="r")
    val_feat = np.load(args.features_dir / "validation_features.npy", mmap_mode="r")
    tgt_feat = np.load(args.features_dir / "target_test_features.npy", mmap_mode="r")
    val_labels = np.load(args.features_dir / "validation_labels.npy")
    tgt_labels = np.load(args.features_dir / "target_test_labels.npy")
    mask_path = args.features_dir / "target_exclude_same_id_mask.npy"
    mask = np.load(mask_path) if mask_path.exists() else np.ones(len(tgt_labels), dtype=bool)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    val_post, tgt_post, scales = _calibrated_posteriors(val_logits, tgt_logits, val_labels, device)

    src_feat = np.asarray(val_feat, dtype=np.float32)
    tgt_feat_m = np.asarray(tgt_feat[mask], dtype=np.float32)
    tgt_post_m = np.asarray(tgt_post[mask], dtype=np.float64)
    tlabels = tgt_labels[mask].astype(np.int64)

    n_t = src_feat.shape[1]
    ood_scores = _ood_per_cutoff(src_feat, val_labels.astype(np.int64), tgt_feat_m)

    # flatten over cutoffs
    tt = np.tile(np.arange(n_t), tgt_feat_m.shape[0]).reshape(n_t, -1).T.reshape(-1)
    wrong = (tgt_post_m.argmax(axis=2) != tlabels[:, None]).astype(np.int8).reshape(-1)
    conf = tgt_post_m.max(axis=2).reshape(-1)

    report: dict[str, Any] = {}
    for name, ood_raw in ood_scores.items():
        ood = ood_raw.reshape(-1)
        report[name] = _evaluate(wrong, conf, ood, tt)
    summary = {
        "features_dir": str(args.features_dir.resolve()),
        "eval_split": "target_exclude_same_id (OOD fit on source validation)",
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "samples": int(tgt_feat_m.shape[0]),
        "overall_wrong_rate": float(wrong.mean()),
        "gate_global_maha_beats_conf": bool(
            report["global_maha"]["delta_combined_minus_conf"] > 0.005
        ),
        "gate_cc_negll_beats_conf": bool(
            report["cc_negll"]["delta_combined_minus_conf"] > 0.005
        ),
    }
    payload = {"summary": summary, "report": report}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", **summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
