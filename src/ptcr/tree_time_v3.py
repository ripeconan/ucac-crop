"""Tree--time v3: calibrated P(correct) with risk-matched AUCST selection.

Fits per-(time, class) isotonic maps from raw max-probability to
P(argmax is correct) on source validation, then chooses a single probability
threshold that maximises validation AUCST.  Optionally enforces a wrong-
publication budget matched to a reference rate (e.g. projected HSC).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ptcr.tree_time_v1 import (
    _aucst_unit,
    _monotone_lock,
    _validate_posterior,
    _wrong_pub_rate,
)


@dataclass
class CalibratedFit:
    # maps[(time, class)] = IsotonicRegression or None if insufficient data
    maps: dict[tuple[int, int], IsotonicRegression | None]
    global_fallback: IsotonicRegression
    threshold: float
    risk_target: float
    val_aucst: float
    val_wrong: float


def _fit_iso(conf: np.ndarray, correct: np.ndarray) -> IsotonicRegression | None:
    if len(conf) < 40 or correct.min() == correct.max():
        return None
    order = np.argsort(conf)
    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    model.fit(conf[order], correct[order])
    return model


def fit_calibrated(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_budget: float | None = None,
    risk_target: float = 0.15,
) -> CalibratedFit:
    values = _validate_posterior(posterior, labels)
    n_samples, n_times, n_classes = values.shape
    conf = values.max(axis=2)
    pred = values.argmax(axis=2)
    correct = (pred == labels[:, None]).astype(np.float64)

    maps: dict[tuple[int, int], IsotonicRegression | None] = {}
    for t in range(n_times):
        for c in range(n_classes):
            mask = pred[:, t] == c
            maps[(t, c)] = _fit_iso(conf[mask, t], correct[mask, t]) if mask.any() else None

    global_fallback = _fit_iso(conf.reshape(-1), correct.reshape(-1))
    if global_fallback is None:
        # Degenerate: identity-like map via two points.
        global_fallback = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        global_fallback.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    calibrated = np.empty_like(conf)
    for t in range(n_times):
        for i in range(n_samples):
            c = int(pred[i, t])
            model = maps.get((t, c)) or global_fallback
            calibrated[i, t] = float(model.predict(np.array([conf[i, t]]))[0])

    budget = risk_budget if risk_budget is not None else risk_target
    best_thr = 0.5
    best_score = -1e18
    best_auc = 0.0
    best_wrong = 1.0
    for thr in np.linspace(0.30, 0.95, 66):
        mask = calibrated >= thr
        traj = _monotone_lock(mask, pred)
        auc = _aucst_unit(traj, labels)
        wrong = _wrong_pub_rate(traj, labels)
        # Hard-ish budget: large penalty if wrong exceeds budget.
        penalty = 0.0 if wrong <= budget + 1e-6 else 5.0 * (wrong - budget)
        score = auc - penalty
        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_auc = auc
            best_wrong = wrong

    return CalibratedFit(
        maps=maps,
        global_fallback=global_fallback,
        threshold=best_thr,
        risk_target=float(budget),
        val_aucst=float(best_auc),
        val_wrong=float(best_wrong),
    )


def _calibrate_array(posterior: np.ndarray, fit: CalibratedFit) -> np.ndarray:
    values = _validate_posterior(posterior)
    conf = values.max(axis=2)
    pred = values.argmax(axis=2)
    out = np.empty_like(conf)
    for t in range(values.shape[1]):
        for i in range(values.shape[0]):
            c = int(pred[i, t])
            model = fit.maps.get((t, c)) or fit.global_fallback
            out[i, t] = float(model.predict(np.array([conf[i, t]]))[0])
    return out


def rollout_calibrated(posterior: np.ndarray, fit: CalibratedFit) -> np.ndarray:
    values = _validate_posterior(posterior)
    pred = values.argmax(axis=2)
    calibrated = _calibrate_array(values, fit)
    mask = calibrated >= fit.threshold
    return _monotone_lock(mask, pred)


def select_calibrated(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    budgets: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35),
) -> CalibratedFit:
    best: CalibratedFit | None = None
    best_auc = -1e18
    for budget in budgets:
        fit = fit_calibrated(posterior, labels, risk_budget=budget)
        if fit.val_aucst > best_auc:
            best_auc = fit.val_aucst
            best = fit
    if best is None:
        raise RuntimeError("v3 selection failed")
    return best
