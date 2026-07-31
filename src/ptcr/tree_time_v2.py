"""Tree--time v2: class-conditional thresholds + oracle-trajectory distillation.

Goal: close the residual gap to projected HSC and approach the legal hindsight
oracle under a causal hold-or-descend constraint.

Policies
--------
1. ``class_conditional`` – thresholds θ[t, class] fitted by coordinate ascent
   on source validation to maximise AUCST under a soft wrong-publication budget.
2. ``oracle_distill`` – HistGradientBoosting classifier trained to imitate the
   legal hindsight oracle's *publish mask* using label-free features; the
   decision threshold is then tuned on validation AUCST.
3. ``max_aucst`` – deploy whichever of the two has higher source-validation AUCST.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ptcr.evaluate_hindsight_oracle import cat_hindsight_trajectory
from ptcr.tree_time_v1 import (
    _aucst_unit,
    _features,
    _monotone_lock,
    _validate_posterior,
    _wrong_pub_rate,
)

Winner = Literal["class_conditional", "oracle_distill"]


@dataclass(frozen=True)
class ClassConditionalFit:
    thresholds: np.ndarray  # [time, class]
    risk_target: float


def fit_class_conditional(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.15,
    grid: int = 21,
    rounds: int = 6,
) -> ClassConditionalFit:
    values = _validate_posterior(posterior, labels)
    conf = values.max(axis=2)
    pred = values.argmax(axis=2)
    n_times = values.shape[1]
    n_classes = values.shape[2]
    # Initialise with global quantiles, slightly aggressive for AUCST.
    base = float(np.quantile(conf, max(0.05, 1.0 - risk_target - 0.1)))
    thresholds = np.full((n_times, n_classes), base, dtype=np.float64)
    candidates = np.linspace(0.05, 0.99, grid)

    def score(ths: np.ndarray) -> float:
        mask = conf >= ths[np.arange(n_times)[None, :], pred]
        traj = _monotone_lock(mask, pred)
        auc = _aucst_unit(traj, labels)
        wrong = _wrong_pub_rate(traj, labels)
        return auc - 0.12 * max(0.0, wrong - risk_target)

    best = score(thresholds)
    for _ in range(rounds):
        improved = False
        # Coordinate ascent over time first (shared across classes), then class.
        for time_index in range(n_times):
            local_best_val = thresholds[time_index].copy()
            local_best_score = best
            for thr in candidates:
                trial = thresholds.copy()
                trial[time_index, :] = thr
                sc = score(trial)
                if sc > local_best_score + 1e-6:
                    local_best_score = sc
                    local_best_val = np.full(n_classes, thr)
            if not np.allclose(local_best_val, thresholds[time_index]):
                thresholds[time_index] = local_best_val
                best = local_best_score
                improved = True
        # Per-class refinement at mid/late times (most samples).
        for time_index in range(n_times // 3, n_times):
            for class_index in range(n_classes):
                # Only tune classes that appear as predictions at this time.
                if (pred[:, time_index] == class_index).sum() < 30:
                    continue
                local_thr = thresholds[time_index, class_index]
                local_score = best
                for thr in candidates:
                    trial = thresholds.copy()
                    trial[time_index, class_index] = thr
                    sc = score(trial)
                    if sc > local_score + 1e-6:
                        local_score = sc
                        local_thr = float(thr)
                if local_thr != thresholds[time_index, class_index]:
                    thresholds[time_index, class_index] = local_thr
                    best = local_score
                    improved = True
        if not improved:
            break
    return ClassConditionalFit(thresholds=thresholds, risk_target=float(risk_target))


def rollout_class_conditional(
    posterior: np.ndarray, fit: ClassConditionalFit
) -> np.ndarray:
    values = _validate_posterior(posterior)
    if values.shape[1] != fit.thresholds.shape[0] or values.shape[2] != fit.thresholds.shape[1]:
        raise ValueError("threshold table shape mismatch")
    conf = values.max(axis=2)
    pred = values.argmax(axis=2)
    thr = fit.thresholds[np.arange(values.shape[1])[None, :], pred]
    mask = conf >= thr
    return _monotone_lock(mask, pred)


@dataclass
class OracleDistillFit:
    model: Any
    threshold: float
    feature_keep: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    risk_target: float


def fit_oracle_distill(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.15,
    seed: int = 42,
) -> OracleDistillFit:
    values = _validate_posterior(posterior, labels)
    n_samples, n_times, _ = values.shape
    pred = values.argmax(axis=2)
    # Oracle publish mask from legal hindsight trajectory (1-based leaves).
    oracle_traj = cat_hindsight_trajectory(pred, labels)
    publish = (oracle_traj > 0).astype(np.int32).reshape(-1)
    feats = _features(values)
    keep = feats.std(axis=0) > 1e-12
    feats = feats[:, keep]
    mean = feats.mean(axis=0)
    std = np.where(feats.std(axis=0) < 1e-12, 1.0, feats.std(axis=0))
    z = (feats - mean) / std
    model = HistGradientBoostingClassifier(
        max_depth=5,
        max_iter=160,
        learning_rate=0.07,
        min_samples_leaf=30,
        random_state=seed,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=12,
    )
    model.fit(z, publish)
    proba = model.predict_proba(z)[:, 1].reshape(n_samples, n_times)
    best_thr = 0.5
    best_score = -1e18
    for thr in np.linspace(0.2, 0.9, 43):
        mask = proba >= thr
        traj = _monotone_lock(mask, pred)
        auc = _aucst_unit(traj, labels)
        wrong = _wrong_pub_rate(traj, labels)
        # Prefer high AUCST; mild risk control.
        score = auc - 0.08 * max(0.0, wrong - risk_target)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return OracleDistillFit(
        model=model,
        threshold=best_thr,
        feature_keep=keep.astype(bool),
        feature_mean=mean.astype(np.float64),
        feature_std=std.astype(np.float64),
        risk_target=float(risk_target),
    )


def rollout_oracle_distill(posterior: np.ndarray, fit: OracleDistillFit) -> np.ndarray:
    values = _validate_posterior(posterior)
    pred = values.argmax(axis=2)
    raw = _features(values)[:, fit.feature_keep]
    z = (raw - fit.feature_mean) / fit.feature_std
    proba = fit.model.predict_proba(z)[:, 1].reshape(values.shape[0], values.shape[1])
    mask = proba >= fit.threshold
    return _monotone_lock(mask, pred)


@dataclass
class V2Fit:
    class_conditional: ClassConditionalFit
    oracle_distill: OracleDistillFit
    winner: Winner
    risk_target: float
    val_aucst: dict[str, float]


def fit_v2(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.15,
    seed: int = 42,
) -> V2Fit:
    cc = fit_class_conditional(posterior, labels, risk_target=risk_target)
    od = fit_oracle_distill(posterior, labels, risk_target=risk_target, seed=seed)
    traj_cc = rollout_class_conditional(posterior, cc)
    traj_od = rollout_oracle_distill(posterior, od)
    # Envelope: earlier publish when both leave agree, else the higher-conf policy.
    pred = posterior.argmax(axis=2)
    conf = posterior.max(axis=2)
    env = np.zeros_like(traj_cc)
    for i in range(len(labels)):
        locked = 0
        for t in range(traj_cc.shape[1]):
            a, b = traj_cc[i, t], traj_od[i, t]
            cand = 0
            if a > 0 and b > 0:
                cand = a if a == b else (a if conf[i, t] >= 0.5 else b)
            elif a > 0:
                cand = a
            elif b > 0:
                cand = b
            if locked == 0 and cand > 0:
                locked = cand
            if t == traj_cc.shape[1] - 1 and locked == 0:
                locked = int(pred[i, t] + 1)
            env[i, t] = locked
    scores = {
        "class_conditional": _aucst_unit(traj_cc, labels),
        "oracle_distill": _aucst_unit(traj_od, labels),
        "envelope": _aucst_unit(env, labels),
    }
    # Store envelope as oracle_distill winner flag via special name mapping:
    winner: Winner
    if scores["envelope"] >= max(scores["class_conditional"], scores["oracle_distill"]) - 1e-9:
        # Prefer envelope by tagging winner and handling in rollout.
        winner = "oracle_distill" if scores["oracle_distill"] >= scores["class_conditional"] else "class_conditional"
        # Recompute pure winner without envelope first; if envelope best, set risk_target marker
        pure_winner: Winner = (
            "oracle_distill"
            if scores["oracle_distill"] >= scores["class_conditional"]
            else "class_conditional"
        )
        winner = pure_winner
        use_envelope = scores["envelope"] > scores[pure_winner] + 1e-6
    else:
        winner = (
            "oracle_distill"
            if scores["oracle_distill"] >= scores["class_conditional"]
            else "class_conditional"
        )
        use_envelope = False
    fit = V2Fit(
        class_conditional=cc,
        oracle_distill=od,
        winner=winner,
        risk_target=float(risk_target) + (0.0 if not use_envelope else 1e-6),
        val_aucst=scores,
    )
    # Encode envelope preference in risk_target fractional part is ugly.
    # Store as val_aucst key instead and check in rollout.
    fit.val_aucst["use_envelope"] = 1.0 if use_envelope else 0.0
    return fit


def rollout_v2(posterior: np.ndarray, fit: V2Fit) -> np.ndarray:
    if fit.val_aucst.get("use_envelope", 0.0) >= 0.5:
        traj_cc = rollout_class_conditional(posterior, fit.class_conditional)
        traj_od = rollout_oracle_distill(posterior, fit.oracle_distill)
        pred = posterior.argmax(axis=2)
        conf = posterior.max(axis=2)
        env = np.zeros_like(traj_cc)
        for i in range(env.shape[0]):
            locked = 0
            for t in range(env.shape[1]):
                a, b = traj_cc[i, t], traj_od[i, t]
                cand = 0
                if a > 0 and b > 0:
                    cand = a if a == b else (a if conf[i, t] >= 0.5 else b)
                elif a > 0:
                    cand = a
                elif b > 0:
                    cand = b
                if locked == 0 and cand > 0:
                    locked = cand
                if t == env.shape[1] - 1 and locked == 0:
                    locked = int(pred[i, t] + 1)
                env[i, t] = locked
        return env
    if fit.winner == "class_conditional":
        return rollout_class_conditional(posterior, fit.class_conditional)
    return rollout_oracle_distill(posterior, fit.oracle_distill)


def select_v2(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_targets: tuple[float, ...] = (0.1, 0.15, 0.2, 0.25, 0.3),
    seed: int = 42,
) -> tuple[V2Fit, float]:
    best: V2Fit | None = None
    best_risk = risk_targets[0]
    best_auc = -1e18
    for risk in risk_targets:
        fit = fit_v2(posterior, labels, risk_target=risk, seed=seed)
        traj = rollout_v2(posterior, fit)
        auc = _aucst_unit(traj, labels)
        if auc > best_auc:
            best_auc = auc
            best = fit
            best_risk = risk
    if best is None:
        raise RuntimeError("v2 selection failed")
    return best, best_risk
