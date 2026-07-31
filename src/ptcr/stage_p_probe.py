"""Stage P representation probe (LEAP-B gate).

Cheap, policy-agnostic test of whether the frozen encoder's penultimate
prefix features carry *incremental* information over the leaf posterior for
the two premises the fitted-Bellman paradigm rests on:

  1. **correctness** — predict whether the current argmax leaf is correct;
  2. **continuation** — predict whether the argmax leaf will be correct at the
     next cutoff (the "future evidence hardens" lever; cf. the two-period
     non-decomposability counterexample).

For each target we cross-fit (cluster-safe, region|parcel) three inputs:
posterior-only ``p_t``, feature-only ``h_t`` (with optional delta), and
combined ``[p_t, h_t]``.  The gate is the *increment*: if feature-only does
not beat posterior-only and combined does not beat posterior-only, stably
across cutoffs, the softmax did not throw away reachable information and the
frozen-feature fitted-Bellman is NO-GO before we build v0.

This is a diagnostic; it does not train the policy and does not count as a
paradigm version.  See ``PARADIGM3_LEAP_DESIGN_2026-07-27.md`` Sec. 8 Stage P.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from ptcr.evaluate_firmbound_gp import _calibrated_posteriors


def _clusters(regions: np.ndarray, parcels: np.ndarray) -> np.ndarray:
    return np.char.add(np.char.add(regions.astype(str), "|"), parcels.astype(str))


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _safe_brier(y: np.ndarray, s: np.ndarray) -> float:
    return float(brier_score_loss(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _safe_logloss(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return float(log_loss(y, s, labels=[0, 1]))


def _make_head(learner: str):
    if learner == "linear":
        return LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", n_jobs=1)
    if learner == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, max_depth=4, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        )
    raise ValueError(f"unknown learner: {learner}")


def _build_matrices(
    posterior: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    target_kind: str,
    *,
    use_delta: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pooled-over-cutoff design matrices for the three inputs.

    Returns (Xp, Xh, Xc, y, cutoff_index).  ``posterior``/``features`` are
    [N, T, D]; rows are (sample, cutoff) pairs.
    """
    n_t = posterior.shape[1]
    rows_Xp, rows_Xh, rows_Xc, rows_y, rows_t = [], [], [], [], []
    for t in range(n_t):
        if target_kind == "next" and t + 1 >= n_t:
            continue
        p_t = posterior[:, t, :].astype(np.float64)
        h_t = features[:, t, :].astype(np.float64)
        if use_delta and t > 0:
            h_inp = np.concatenate([h_t, h_t - features[:, t - 1, :].astype(np.float64)], axis=1)
        elif use_delta:
            h_inp = np.concatenate([h_t, np.zeros_like(h_t)], axis=1)
        else:
            h_inp = h_t
        if target_kind == "correct":
            y = (p_t.argmax(axis=1) == labels).astype(np.int8)
        else:
            y = (
                posterior[:, t + 1, :].astype(np.float64).argmax(axis=1) == labels
            ).astype(np.int8)
        rows_Xp.append(p_t)
        rows_Xh.append(h_inp)
        rows_Xc.append(np.concatenate([p_t, h_inp], axis=1))
        rows_y.append(y)
        rows_t.append(np.full(len(y), t, dtype=np.int16))
    return (
        np.concatenate(rows_Xp, axis=0),
        np.concatenate(rows_Xh, axis=0),
        np.concatenate(rows_Xc, axis=0),
        np.concatenate(rows_y, axis=0),
        np.concatenate(rows_t, axis=0),
    )


def _crossfit_predict(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    learner: str = "gbm",
    n_splits: int = 5,
) -> np.ndarray:
    """Out-of-fold probability predictions from a capacity-matched head.

    The same head family is used for all three inputs (posterior / feature /
    combined) so the comparison isolates the *input*, not the learner.  GBM is
    the default for the gate: it is permissive of nonlinear feature signal,
    reducing false NO-GO risk relative to a linear head.  GroupKFold by
    region|parcel prevents same-parcel leakage between train and held-out folds.
    """
    n_splits = min(n_splits, len(np.unique(groups)))
    out = np.full(len(y), np.nan, dtype=np.float64)
    kf = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in kf.split(x, y, groups):
        head = _make_head(learner)
        head.fit(x[train_idx], y[train_idx])
        out[test_idx] = head.predict_proba(x[test_idx])[:, 1]
    return out


def _metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    return {
        "auc": _safe_auc(y, s),
        "brier": _safe_brier(y, s),
        "logloss": _safe_logloss(y, s),
        "n": int(np.isfinite(s).sum()),
    }


def _per_cutoff(
    posterior: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    clusters: np.ndarray,
    cutoffs: list[int],
    *,
    use_delta: bool,
    learner: str = "gbm",
) -> dict[str, Any]:
    n_t = posterior.shape[1]
    report: dict[str, Any] = {}
    pooled = {"correct": {}, "next": {}}
    for target_kind in ("correct", "next"):
        Xp, Xh, Xc, y, tt = _build_matrices(
            posterior, features, labels, target_kind, use_delta=use_delta
        )
        grp = np.tile(clusters, int(len(y) / len(clusters)))
        sp = _crossfit_predict(Xp, y, grp, learner=learner)
        sh = _crossfit_predict(Xh, y, grp, learner=learner)
        sc = _crossfit_predict(Xc, y, grp, learner=learner)
        pooled[target_kind] = {
            "posterior": _metrics(y, sp),
            "feature": _metrics(y, sh),
            "combined": _metrics(y, sc),
            "delta_feature_minus_posterior_auc": _safe_auc(y, sh) - _safe_auc(y, sp),
            "delta_combined_minus_posterior_auc": _safe_auc(y, sc) - _safe_auc(y, sp),
        }
        per_t: dict[int, dict[str, float]] = {}
        for t in np.unique(tt):
            m = tt == t
            per_t[int(t)] = {
                "posterior_auc": _safe_auc(y[m], sp[m]),
                "feature_auc": _safe_auc(y[m], sh[m]),
                "combined_auc": _safe_auc(y[m], sc[m]),
                "n": int(m.sum()),
            }
        report[target_kind] = {"pooled": pooled[target_kind], "per_cutoff": per_t}
    return report


def _transfer_eval(
    val_post: np.ndarray,
    val_feat: np.ndarray,
    val_labels: np.ndarray,
    tgt_post: np.ndarray,
    tgt_feat: np.ndarray,
    tgt_labels: np.ndarray,
    *,
    use_delta: bool,
    learner: str = "gbm",
) -> dict[str, Any]:
    """Train the correctness/continuation head on SOURCE validation, evaluate
    on TARGET — the deployable transfer test.

    A target cross-fit that shows a feature advantage is not deployable on its
    own (it used target labels).  The advantage only matters if it survives
    source->target transfer, which is what this measures.  The same capacity-
    matched head is fit on each of the three inputs over the pooled source
    rows and scored on the pooled target rows.
    """
    report: dict[str, Any] = {}
    for target_kind in ("correct", "next"):
        Xp_tr, Xh_tr, Xc_tr, y_tr, _ = _build_matrices(
            val_post, val_feat, val_labels, target_kind, use_delta=use_delta
        )
        Xp_te, Xh_te, Xc_te, y_te, tt_te = _build_matrices(
            tgt_post, tgt_feat, tgt_labels, target_kind, use_delta=use_delta
        )
        head_p = _make_head(learner); head_p.fit(Xp_tr, y_tr); sp = head_p.predict_proba(Xp_te)[:, 1]
        head_h = _make_head(learner); head_h.fit(Xh_tr, y_tr); sh = head_h.predict_proba(Xh_te)[:, 1]
        head_c = _make_head(learner); head_c.fit(Xc_tr, y_tr); sc = head_c.predict_proba(Xc_te)[:, 1]
        pooled = {
            "posterior": _metrics(y_te, sp),
            "feature": _metrics(y_te, sh),
            "combined": _metrics(y_te, sc),
            "delta_feature_minus_posterior_auc": _safe_auc(y_te, sh) - _safe_auc(y_te, sp),
            "delta_combined_minus_posterior_auc": _safe_auc(y_te, sc) - _safe_auc(y_te, sp),
        }
        per_t: dict[int, dict[str, float]] = {}
        for t in np.unique(tt_te):
            m = tt_te == t
            per_t[int(t)] = {
                "posterior_auc": _safe_auc(y_te[m], sp[m]),
                "feature_auc": _safe_auc(y_te[m], sh[m]),
                "combined_auc": _safe_auc(y_te[m], sc[m]),
                "n": int(m.sum()),
            }
        report[target_kind] = {"pooled": pooled, "per_cutoff": per_t}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "target"], default="validation")
    parser.add_argument(
        "--learner", choices=["gbm", "linear"], default="gbm",
        help="capacity-matched head for all inputs; gbm is permissive (gate default)",
    )
    parser.add_argument("--no-delta", action="store_true", help="drop the h_t - h_{t-1} delta")
    parser.add_argument(
        "--transfer-eval", action="store_true",
        help="train the head on source validation, evaluate on target (exclude_same_id); "
        "the deployable source->target transfer test (overrides --split)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--max-rows", type=int, default=0,
        help="if >0, randomly subsample at most this many samples (seed-fixed) "
        "before the per-cutoff expansion, to bound GBM cost on large splits",
    )
    args = parser.parse_args()

    meta = json.loads((args.features_dir / "metadata.json").read_text(encoding="utf-8"))
    cutoffs = [int(v) for v in meta["cutoff_days"]]
    val_logits = np.load(args.features_dir / "validation_logits.npy", mmap_mode="r")
    tgt_logits = np.load(args.features_dir / "target_test_logits.npy", mmap_mode="r")
    val_feat = np.load(args.features_dir / "validation_features.npy", mmap_mode="r")
    tgt_feat = np.load(args.features_dir / "target_test_features.npy", mmap_mode="r")
    val_labels = np.load(args.features_dir / "validation_labels.npy")
    tgt_labels = np.load(args.features_dir / "target_test_labels.npy")
    mask = np.load(args.features_dir / "target_exclude_same_id_mask.npy")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    val_post, tgt_post, scales = _calibrated_posteriors(val_logits, tgt_logits, val_labels, device)

    split_prefix = "target_test" if args.split == "target" else args.split
    regions = np.load(args.features_dir / f"{split_prefix}_regions.npy")
    parcels = np.load(args.features_dir / f"{split_prefix}_parcel_ids.npy")
    if args.split == "validation":
        posterior, features, labels = val_post, val_feat, val_labels
    else:
        posterior, features, labels = tgt_post[mask], tgt_feat[mask], tgt_labels[mask]
    clusters = _clusters(regions, parcels)

    if args.transfer_eval:
        # train on full source validation, evaluate on target (exclude_same_id)
        val_regions = np.load(args.features_dir / "validation_regions.npy")
        val_parcels = np.load(args.features_dir / "validation_parcel_ids.npy")
        report = _transfer_eval(
            np.asarray(val_post, dtype=np.float64),
            np.asarray(val_feat, dtype=np.float32),
            val_labels.astype(np.int64),
            np.asarray(tgt_post[mask], dtype=np.float64),
            np.asarray(tgt_feat[mask], dtype=np.float32),
            tgt_labels[mask].astype(np.int64),
            use_delta=not args.no_delta,
            learner=args.learner,
        )
        eval_split = "target_exclude_same_id (train=validation)"
        eval_samples = int(mask.sum())
        eval_clusters = int(len(np.unique(_clusters(
            np.load(args.features_dir / "target_test_regions.npy")[mask],
            np.load(args.features_dir / "target_test_parcel_ids.npy")[mask],
        ))))
    else:
        if args.max_rows and len(labels) > args.max_rows:
            rng = np.random.default_rng(0)
            keep = rng.choice(len(labels), size=args.max_rows, replace=False)
            keep.sort()
            posterior = posterior[keep]
            features = features[keep]
            labels = labels[keep]
            clusters = clusters[keep]
        report = _per_cutoff(
            np.asarray(posterior, dtype=np.float64),
            np.asarray(features, dtype=np.float32),
            labels.astype(np.int64),
            clusters,
            cutoffs,
            use_delta=not args.no_delta,
            learner=args.learner,
        )
        eval_split = args.split
        eval_samples = int(len(labels))
        eval_clusters = int(len(np.unique(clusters)))
    # Leakage sanity: a frozen prefix must not predict correctness perfectly.
    max_auc = max(
        abs(report[k]["pooled"]["feature"]["auc"]) for k in ("correct", "next")
    )
    summary = {
        "features_dir": str(args.features_dir.resolve()),
        "mode": "transfer_eval" if args.transfer_eval else "crossfit",
        "eval_split": eval_split,
        "cutoff_days": cutoffs,
        "inverse_temperatures": scales,
        "use_delta": not args.no_delta,
        "learner": args.learner,
        "samples": eval_samples,
        "n_clusters": eval_clusters,
        "max_feature_auc": float(max_auc),
        "leakage_flag": bool(max_auc > 0.995),
        "gate_correct_feature_beats_posterior": bool(
            report["correct"]["pooled"]["delta_feature_minus_posterior_auc"] > 0
        ),
        "gate_next_feature_beats_posterior": bool(
            report["next"]["pooled"]["delta_feature_minus_posterior_auc"] > 0
        ),
        "gate_combined_adds_info_correct": bool(
            report["correct"]["pooled"]["delta_combined_minus_posterior_auc"] > 0.002
        ),
        "gate_combined_adds_info_next": bool(
            report["next"]["pooled"]["delta_combined_minus_posterior_auc"] > 0.002
        ),
    }
    payload = {"summary": summary, "report": report}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", **summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
