"""Tree--time v1: stronger causal wait/hold/descend policies.

Three complementary source-only policies share the same frozen posterior and
emit non-revocable trajectories (ROOT/leaf for CatCrops, HCAT nodes for Euro):

1. ``safe_correct`` – gradient-boosted (or logistic) estimate of
   P(argmax correct | features); descend when calibrated probability clears a
   source-selected bar.
2. ``joint_threshold`` – one confidence threshold per cutoff, jointly tuned on
   validation to maximise AUCST under a wrong-publication budget, then applied
   with hold-or-descend locking.
3. ``blend`` – source-selected mixture: at each time take the descend decision
   of the policy that yields higher validation AUCST in that confidence/time
   regime (implemented as pick-best-of-two full trajectories on val, then the
   winner is deployed).

All fitting uses source validation labels only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PolicyName = Literal["safe_correct", "joint_threshold", "blend"]


def _validate_posterior(posterior: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] < 2 or values.shape[2] < 2:
        raise ValueError("posterior must have shape [samples, time>=2, classes>=2]")
    if labels is not None:
        targets = np.asarray(labels)
        if targets.shape != (values.shape[0],):
            raise ValueError("labels must match posterior samples")
        if (targets < 0).any() or (targets >= values.shape[2]).any():
            raise ValueError("labels must be in-range source class indices")
    return values


def _features(posterior: np.ndarray) -> np.ndarray:
    """Build per-(sample,time) features without using labels."""

    values = _validate_posterior(posterior)
    n_samples, n_times, n_classes = values.shape
    conf = values.max(axis=2)
    pred = values.argmax(axis=2)
    # second-best probability for margin
    part = np.partition(values, -2, axis=2)
    second = part[:, :, -2]
    margin = conf - second
    # entropy
    logp = np.log(np.clip(values, 1e-12, 1.0))
    entropy = -(values * logp).sum(axis=2)
    time_frac = np.linspace(0.0, 1.0, n_times, dtype=np.float64)[None, :].repeat(n_samples, 0)
    remain = 1.0 - time_frac
    conf_delta = np.zeros_like(conf)
    conf_delta[:, 1:] = conf[:, 1:] - conf[:, :-1]
    # top-3 probs (padded if fewer classes)
    topk = min(3, n_classes)
    top = np.sort(values, axis=2)[:, :, -topk:]
    if topk < 3:
        pad = np.zeros((n_samples, n_times, 3 - topk), dtype=np.float64)
        top = np.concatenate([pad, top], axis=2)
    # predicted class as cyclic features (avoid huge one-hot for 100+ classes)
    pred_sin = np.sin(2 * np.pi * pred / n_classes)
    pred_cos = np.cos(2 * np.pi * pred / n_classes)
    feats = np.stack(
        [
            conf,
            margin,
            entropy,
            time_frac,
            remain,
            conf_delta,
            top[:, :, 0],
            top[:, :, 1],
            top[:, :, 2],
            pred_sin,
            pred_cos,
            conf * time_frac,
            margin * remain,
        ],
        axis=2,
    )
    return feats.reshape(n_samples * n_times, feats.shape[2])


def _aucst_unit(trajectory: np.ndarray, labels: np.ndarray) -> float:
    published = trajectory > 0
    correct = published & ((trajectory - 1) == labels[:, None])
    y = np.asarray([0.0, *correct.mean(axis=0)], dtype=np.float64)
    x = np.arange(len(y), dtype=np.float64)
    return float(np.trapezoid(y, x) / max(x[-1], 1.0))


def _aucst_calendar(trajectory: np.ndarray, labels: np.ndarray, cutoffs: list[int]) -> float:
    published = trajectory > 0
    correct = published & ((trajectory - 1) == labels[:, None])
    x = np.asarray([0, *cutoffs], dtype=np.float64)
    y = np.asarray([0.0, *correct.mean(axis=0)], dtype=np.float64)
    return float(np.trapezoid(y, x) / x[-1])


def _wrong_pub_rate(trajectory: np.ndarray, labels: np.ndarray) -> float:
    published = trajectory > 0
    wrong = published & ((trajectory - 1) != labels[:, None])
    return float(wrong.mean())


def _monotone_lock(publish_mask: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """First True in publish_mask locks the predicted leaf (1-based) forever."""

    if publish_mask.shape != predicted.shape:
        raise ValueError("mask and predictions must match")
    n_samples, n_times = predicted.shape
    trajectory = np.zeros((n_samples, n_times), dtype=np.int32)
    locked = np.zeros(n_samples, dtype=np.int32)
    for time_index in range(n_times):
        acquire = (locked == 0) & publish_mask[:, time_index]
        locked[acquire] = predicted[acquire, time_index] + 1
        # force horizon
        if time_index == n_times - 1:
            still = locked == 0
            locked[still] = predicted[still, time_index] + 1
        trajectory[:, time_index] = locked
    return trajectory


@dataclass
class SafeCorrectFit:
    model: Any
    probability_threshold: float
    risk_target: float
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_keep: np.ndarray
    use_boosting: bool


def fit_safe_correct(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.1,
    seed: int = 42,
    use_boosting: bool = True,
) -> SafeCorrectFit:
    """Fit P(argmax correct) and choose a probability threshold on validation."""

    values = _validate_posterior(posterior, labels)
    n_samples, n_times, _ = values.shape
    predicted = values.argmax(axis=2)
    correct = (predicted == labels[:, None]).astype(np.int32).reshape(-1)
    feats = _features(values)
    keep = feats.std(axis=0) > 1e-12
    if not keep.any():
        raise RuntimeError("feature matrix is degenerate")
    feats = feats[:, keep]
    mean = feats.mean(axis=0)
    scale = feats.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    z = (feats - mean) / scale

    if use_boosting:
        model: Any = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=120,
            learning_rate=0.08,
            min_samples_leaf=40,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
        )
        model.fit(z, correct)
        proba = model.predict_proba(z)[:, 1]
    else:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        model.fit(feats, correct)
        proba = model.predict_proba(feats)[:, 1]
        mean = np.zeros(feats.shape[1], dtype=np.float64)
        scale = np.ones(feats.shape[1], dtype=np.float64)

    proba = proba.reshape(n_samples, n_times)
    best_thr = 0.5
    best_score = -1e18
    for thr in np.linspace(0.35, 0.95, 37):
        mask = proba >= thr
        mask &= values.max(axis=2) >= max(0.2, 1.0 - risk_target - 0.35)
        traj = _monotone_lock(mask, predicted)
        auc = _aucst_unit(traj, labels)
        wrong = _wrong_pub_rate(traj, labels)
        score = auc - 0.15 * max(0.0, wrong - risk_target)
        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return SafeCorrectFit(
        model=model,
        probability_threshold=best_thr,
        risk_target=float(risk_target),
        feature_mean=mean.astype(np.float64),
        feature_std=scale.astype(np.float64),
        feature_keep=keep.astype(bool),
        use_boosting=use_boosting,
    )


def rollout_safe_correct(posterior: np.ndarray, fit: SafeCorrectFit) -> np.ndarray:
    values = _validate_posterior(posterior)
    predicted = values.argmax(axis=2)
    raw = _features(values)[:, fit.feature_keep]
    if fit.use_boosting:
        z = (raw - fit.feature_mean) / fit.feature_std
        proba = fit.model.predict_proba(z)[:, 1].reshape(values.shape[0], values.shape[1])
    else:
        proba = fit.model.predict_proba(raw)[:, 1].reshape(values.shape[0], values.shape[1])
    mask = proba >= fit.probability_threshold
    mask &= values.max(axis=2) >= max(0.2, 1.0 - fit.risk_target - 0.35)
    return _monotone_lock(mask, predicted)


@dataclass(frozen=True)
class JointThresholdFit:
    thresholds: np.ndarray  # [time]
    risk_target: float


def fit_joint_threshold(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.1,
    grid: int = 25,
) -> JointThresholdFit:
    """Coordinate-ascent confidence thresholds maximising validation AUCST."""

    values = _validate_posterior(posterior, labels)
    conf = values.max(axis=2)
    predicted = values.argmax(axis=2)
    n_times = values.shape[1]
    # Initialise from independent quantile thresholds at each time.
    thresholds = np.empty(n_times, dtype=np.float64)
    for time_index in range(n_times):
        # Start moderately selective.
        thresholds[time_index] = float(np.quantile(conf[:, time_index], 1.0 - risk_target))

    def score(ths: np.ndarray) -> float:
        mask = conf >= ths[None, :]
        traj = _monotone_lock(mask, predicted)
        auc = _aucst_unit(traj, labels)
        wrong = _wrong_pub_rate(traj, labels)
        return auc - 0.2 * max(0.0, wrong - risk_target)

    candidates = np.linspace(0.05, 0.99, grid)
    best = score(thresholds)
    improved = True
    rounds = 0
    while improved and rounds < 8:
        improved = False
        rounds += 1
        for time_index in range(n_times):
            local_best = thresholds[time_index]
            local_score = best
            for thr in candidates:
                trial = thresholds.copy()
                trial[time_index] = thr
                # Encourage non-increasing thresholds over time (more confident early is harder).
                sc = score(trial)
                if sc > local_score + 1e-6:
                    local_score = sc
                    local_best = float(thr)
            if local_best != thresholds[time_index]:
                thresholds[time_index] = local_best
                best = local_score
                improved = True
    return JointThresholdFit(thresholds=thresholds, risk_target=float(risk_target))


def rollout_joint_threshold(posterior: np.ndarray, fit: JointThresholdFit) -> np.ndarray:
    values = _validate_posterior(posterior)
    if values.shape[1] != len(fit.thresholds):
        raise ValueError("threshold schedule length mismatch")
    conf = values.max(axis=2)
    predicted = values.argmax(axis=2)
    mask = conf >= fit.thresholds[None, :]
    return _monotone_lock(mask, predicted)


@dataclass
class BlendFit:
    safe: SafeCorrectFit
    joint: JointThresholdFit
    winner: PolicyName
    risk_target: float


def fit_blend(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_target: float = 0.1,
    seed: int = 42,
) -> BlendFit:
    safe = fit_safe_correct(posterior, labels, risk_target=risk_target, seed=seed)
    joint = fit_joint_threshold(posterior, labels, risk_target=risk_target)
    traj_safe = rollout_safe_correct(posterior, safe)
    traj_joint = rollout_joint_threshold(posterior, joint)
    auc_safe = _aucst_unit(traj_safe, labels)
    auc_joint = _aucst_unit(traj_joint, labels)
    # Also evaluate pointwise OR: publish if either policy would (more aggressive).
    pred = posterior.argmax(axis=2)
    conf = posterior.max(axis=2)
    # Reconstruct safe mask approximately via trajectories first-publish times is hard;
    # compare three finished trajectories including earlier-envelope.
    earlier = np.zeros_like(traj_safe)
    for i in range(len(labels)):
        # take the earlier lock of the two trajectories when leaves agree; else safer
        s = traj_safe[i]
        j = traj_joint[i]
        out = np.zeros_like(s)
        locked = 0
        for t in range(len(s)):
            cand = 0
            if s[t] > 0 and j[t] > 0:
                # if same leaf take it; if disagree wait unless late
                if s[t] == j[t]:
                    cand = s[t]
                elif t >= len(s) - 2:
                    cand = s[t] if conf[i, t] >= joint.thresholds[t] else j[t]
            elif s[t] > 0:
                cand = s[t]
            elif j[t] > 0:
                cand = j[t]
            if locked == 0 and cand > 0:
                locked = cand
            if t == len(s) - 1 and locked == 0:
                locked = int(pred[i, t] + 1)
            out[t] = locked
        earlier[i] = out
    auc_earlier = _aucst_unit(earlier, labels)
    scores = {
        "safe_correct": auc_safe,
        "joint_threshold": auc_joint,
        "blend": auc_earlier,
    }
    winner: PolicyName = max(scores, key=scores.get)  # type: ignore[arg-type]
    return BlendFit(safe=safe, joint=joint, winner=winner, risk_target=float(risk_target))


def rollout_blend(posterior: np.ndarray, fit: BlendFit) -> np.ndarray:
    if fit.winner == "safe_correct":
        return rollout_safe_correct(posterior, fit.safe)
    if fit.winner == "joint_threshold":
        return rollout_joint_threshold(posterior, fit.joint)
    # envelope blend
    traj_safe = rollout_safe_correct(posterior, fit.safe)
    traj_joint = rollout_joint_threshold(posterior, fit.joint)
    pred = posterior.argmax(axis=2)
    conf = posterior.max(axis=2)
    out = np.zeros_like(traj_safe)
    for i in range(len(out)):
        locked = 0
        for t in range(out.shape[1]):
            s, j = traj_safe[i, t], traj_joint[i, t]
            cand = 0
            if s > 0 and j > 0:
                cand = s if s == j or conf[i, t] >= fit.joint.thresholds[t] else j
            elif s > 0:
                cand = s
            elif j > 0:
                cand = j
            if locked == 0 and cand > 0:
                locked = cand
            if t == out.shape[1] - 1 and locked == 0:
                locked = int(pred[i, t] + 1)
            out[i, t] = locked
    return out


def select_risk_and_fit(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    risk_targets: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3),
    seed: int = 42,
) -> tuple[BlendFit, float, dict[str, float]]:
    """Source-only risk selection maximising validation AUCST."""

    best: BlendFit | None = None
    best_risk = risk_targets[0]
    best_auc = -1e18
    audit: dict[str, float] = {}
    for risk in risk_targets:
        fit = fit_blend(posterior, labels, risk_target=risk, seed=seed)
        traj = rollout_blend(posterior, fit)
        auc = _aucst_unit(traj, labels)
        audit[str(risk)] = auc
        if auc > best_auc:
            best_auc = auc
            best = fit
            best_risk = risk
    if best is None:
        raise RuntimeError("risk selection failed")
    return best, best_risk, audit
