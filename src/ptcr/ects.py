"""Unified adapters for early-classification trigger policies.

The adapter deliberately separates the chronological classifier from the
trigger policy.  Every policy receives the same calibrated posterior tensor
with shape ``[sample, cutoff, class]`` and returns a first stopping index.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class _EconomyPriorCostView:
    """Correct the upstream initial-prior line for validation-absent classes.

    EconomyGamma otherwise consumes the full cost matrices.  Its initial-cost
    line alone multiplies counts over observed labels by a full output row and
    indexes that row in compressed-label coordinates.  This view maps that
    one tuple access back to the fixed classifier class indices.
    """

    def __init__(self, base: Any, present_classes: np.ndarray) -> None:
        self.base = base
        self.present_classes = np.asarray(present_classes, dtype=np.int64)

    def __getitem__(self, key: Any) -> Any:
        if (
            isinstance(key, tuple)
            and len(key) == 3
            and isinstance(key[2], slice)
            and key[2] == slice(None)
        ):
            time_index, compressed_row, _ = key
            actual_row = int(self.present_classes[int(compressed_row)])
            full_row = np.asarray(self.base[time_index, actual_row, :])
            return full_row[self.present_classes]
        return self.base[key]

    def __len__(self) -> int:
        return len(self.base)


def _confusion_matrix_allow_empty(
    original: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    labels: np.ndarray,
    normalize: str | None = None,
) -> np.ndarray:
    """Restore the empty-group NaN behavior expected by pinned EconomyGamma."""

    if len(y_true) == 0:
        return np.full((len(labels), len(labels)), np.nan, dtype=np.float64)
    return original(y_true, y_pred, labels=labels, normalize=normalize)


@dataclass(frozen=True)
class PolicyDecision:
    """First stopping decision and the corresponding flat prediction."""

    stop_index: np.ndarray
    predictions: np.ndarray


def validate_posteriors(posterior: np.ndarray) -> np.ndarray:
    """Validate and return a floating posterior trajectory."""

    values = np.asarray(posterior)
    if values.ndim != 3 or min(values.shape) < 1:
        raise ValueError("posterior must have shape [samples, time, classes]")
    if values.shape[2] < 2:
        raise ValueError("posterior must contain at least two classes")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("posterior values must be finite and non-negative")
    if not np.allclose(values.sum(axis=2), 1.0, atol=1e-5):
        raise ValueError("posterior class probabilities must sum to one")
    return values


def first_stop(trigger_mask: np.ndarray) -> np.ndarray:
    """Return the first trigger per sample, forcing a decision at the horizon."""

    mask = np.asarray(trigger_mask, dtype=bool)
    if mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError("trigger_mask must have shape [samples, time]")
    mask = mask.copy()
    mask[:, -1] = True
    return mask.argmax(axis=1).astype(np.int32)


def rollout_trigger(
    trigger: Any,
    posterior: np.ndarray,
    timestamps: np.ndarray | list[int],
) -> PolicyDecision:
    """Run an ``ml_edm`` trigger at each cutoff and take its first decision."""

    values = validate_posteriors(posterior)
    times = np.asarray(timestamps, dtype=np.int64)
    if times.shape != (values.shape[1],) or (np.diff(times) <= 0).any():
        raise ValueError("timestamps must be a strictly increasing vector matching time")

    trigger_name = type(trigger).__name__
    if trigger_name == "TEASER":
        masks = _rollout_teaser_vectorized(trigger, values)
    elif trigger_name == "EconomyGamma":
        masks = _rollout_economy_vectorized(trigger, values, times)
    elif trigger_name == "CALIMERA":
        masks = _rollout_calimera_vectorized(trigger, values)
    else:
        masks = _rollout_generic(trigger, values, times)

    stop_index = first_stop(masks)
    rows = np.arange(len(values))
    predictions = values[rows, stop_index].argmax(axis=1).astype(np.int32)
    return PolicyDecision(stop_index, predictions)


def _rollout_generic(trigger: Any, values: np.ndarray, times: np.ndarray) -> np.ndarray:
    masks = np.zeros(values.shape[:2], dtype=bool)
    for time_index, timestamp in enumerate(times):
        # BaseTriggerModel uses only each row length to identify the current
        # timestamp.  The actual series values remain owned by our encoder.
        # Upstream BaseTriggerModel only uses ``len(row)`` to recover the
        # current timestamp.  Reuse one immutable range instead of allocating
        # an otherwise unused dense [samples, cutoff_day] array.
        dummy_prefix = [range(int(timestamp))] * len(values)
        if getattr(trigger, "require_past_probas", False):
            trigger_input = values[:, : time_index + 1]
        else:
            trigger_input = values[:, time_index]
        masks[:, time_index] = np.asarray(
            trigger.predict(dummy_prefix, trigger_input), dtype=bool
        )
    return masks


def _rollout_teaser_vectorized(trigger: Any, values: np.ndarray) -> np.ndarray:
    """Batch-equivalent rollout of the pinned official TEASER trigger."""

    if len(trigger.master_clfs) != values.shape[1]:
        raise ValueError("TEASER master classifier count does not match posterior time")
    predicted = values.argmax(axis=2)
    accepted = np.empty(values.shape[:2], dtype=bool)
    for time_index, classifier in enumerate(trigger.master_clfs):
        features = trigger._generate_features(values[:, time_index])
        accepted[:, time_index] = np.asarray(classifier.predict(features)) == 1
    width = int(trigger.best_v)
    if not 1 <= width <= values.shape[1]:
        raise ValueError("TEASER best_v is outside the cutoff horizon")
    masks = np.zeros(values.shape[:2], dtype=bool)
    for time_index in range(width - 1, values.shape[1]):
        start = time_index - width + 1
        stable = np.all(
            predicted[:, start : time_index + 1]
            == predicted[:, start : start + 1],
            axis=1,
        )
        masks[:, time_index] = (
            stable & accepted[:, start : time_index + 1].all(axis=1)
        )
    # The pinned scalar implementation rescans every prior window at each
    # timestamp, so a previously satisfied window remains triggered.
    return np.maximum.accumulate(masks, axis=1)


def _rollout_economy_vectorized(
    trigger: Any, values: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """Batch-equivalent rollout of the pinned official EconomyGamma trigger."""

    masks = np.zeros(values.shape[:2], dtype=bool)
    for time_index, timestamp in enumerate(times):
        posterior = values[:, time_index]
        if trigger.multiclass:
            aggregated = np.apply_along_axis(
                trigger.aggregation_function, 1, posterior
            )
        else:
            aggregated = posterior[:, 0]
        groups = np.sum(
            aggregated[:, None] >= np.asarray(trigger.thresholds[time_index])[None, :],
            axis=1,
        ).astype(np.int64)
        lookup = np.empty(trigger.nb_intervals, dtype=bool)
        for group in range(trigger.nb_intervals):
            costs = trigger._get_costs(
                [group], int(timestamp), trigger.nb_intervals
            )[0]
            lookup[group] = int(np.argmin(costs)) == 0
        masks[:, time_index] = lookup[groups]
    return masks


def _rollout_calimera_vectorized(trigger: Any, values: np.ndarray) -> np.ndarray:
    """Batch-equivalent rollout of the pinned official CALIMERA trigger."""

    masks = np.zeros(values.shape[:2], dtype=bool)
    placeholder_labels = np.zeros(len(values), dtype=np.int64)
    for time_index in range(values.shape[1] - 1):
        features, _ = trigger._generate_features(
            values[:, time_index], time_index, placeholder_labels
        )
        difference = np.asarray(trigger.halters[time_index].predict(features))
        masks[:, time_index] = difference > 0
    masks[:, -1] = True
    return masks


def policy_metrics(
    posterior: np.ndarray,
    labels: np.ndarray,
    decision: PolicyDecision,
    timestamps: np.ndarray | list[int],
    cost: float,
) -> dict[str, float | int]:
    """Report flat error/earliness metrics, excluding unknown flat labels."""

    values = validate_posteriors(posterior)
    targets = np.asarray(labels)
    times = np.asarray(timestamps)
    if targets.shape != (len(values),):
        raise ValueError("labels must match the posterior sample dimension")
    if decision.stop_index.shape != targets.shape or decision.predictions.shape != targets.shape:
        raise ValueError("policy decision must contain one row per sample")
    if cost < 0:
        raise ValueError("cost must be non-negative")
    known = targets >= 0
    accuracy = (
        float((decision.predictions[known] == targets[known]).mean()) if known.any() else 0.0
    )
    if known.any():
        matrix = np.bincount(
            targets[known] * values.shape[2] + decision.predictions[known],
            minlength=values.shape[2] ** 2,
        ).reshape(values.shape[2], values.shape[2])
        true_positive = np.diag(matrix)
        support = matrix.sum(axis=1)
        predicted = matrix.sum(axis=0)
        precision = true_positive / np.maximum(predicted, 1)
        recall = true_positive / np.maximum(support, 1)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        macro_f1 = float(f1[support > 0].mean())
    else:
        macro_f1 = 0.0
    mean_index = float(decision.stop_index.mean())
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_cutoff_day": float(times[decision.stop_index].mean()),
        "mean_stop_index": mean_index,
        "forced_horizon_fraction": float(
            (decision.stop_index == values.shape[1] - 1).mean()
        ),
        "flat_bayes_risk": float((1.0 - accuracy) + cost * mean_index),
        "known_label_samples": int(known.sum()),
        "unknown_label_samples": int((~known).sum()),
        "total_samples": len(targets),
    }


def load_ml_edm(source: Path) -> tuple[dict[str, type[Any]], type[Any]]:
    """Load policy classes from a frozen official ``ml_edm`` checkout."""

    package_root = source.resolve() / "src"
    if not package_root.is_dir():
        raise FileNotFoundError(f"ml_edm source tree not found: {package_root}")
    sys.path.insert(0, str(package_root))
    try:
        import ml_edm.cost_matrices as cost_module
        from ml_edm.trigger._calimera import CALIMERA
        from ml_edm.trigger._economy import EconomyGamma
        from ml_edm.trigger._teaser import TEASER
    finally:
        sys.path.pop(0)
    loaded_file = Path(cost_module.__file__).resolve()
    if package_root not in loaded_file.parents:
        raise RuntimeError(f"ml_edm was already imported from a different source: {loaded_file}")
    CostMatrices = cost_module.CostMatrices
    return {"teaser": TEASER, "economy": EconomyGamma, "calimera": CALIMERA}, CostMatrices


def _validate_cost_matrix_contract(
    cost_matrices: Any,
    classes: int,
    time_steps: int,
    cost: float,
) -> None:
    """Pin the frozen ml_edm convention to unit error plus step delay."""

    expected_error = 1.0 - np.eye(classes)
    expected = np.stack(
        [expected_error + cost * time_index for time_index in range(time_steps)]
    )
    values = np.asarray(cost_matrices.values)
    if values.shape != expected.shape or not np.allclose(values, expected, atol=1e-12):
        raise RuntimeError(
            "the loaded ml_edm CostMatrices semantics differ from the frozen adapter contract"
        )


def _fit_with_fixed_output_classes(
    trigger: Any,
    values: np.ndarray,
    targets: np.ndarray,
    times: np.ndarray,
    cost_matrices: Any,
) -> Any:
    """Initialize upstream state against the classifier's full output space."""

    dummy_series = np.empty((len(values), int(times[-1])), dtype=np.float32)
    trigger.max_length = dummy_series.shape[1]
    trigger.n_timestamps = values.shape[1]
    trigger.ts = dummy_series
    trigger.classes_ = np.arange(values.shape[2])
    trigger.n_classes = values.shape[2]
    trigger.class_prior = np.bincount(
        targets, minlength=values.shape[2]
    ).astype(np.float64) / len(targets)
    present_classes = np.unique(targets)
    fit_cost_matrices = cost_matrices
    if (
        type(trigger).__name__ == "EconomyGamma"
        and len(present_classes) != values.shape[2]
    ):
        fit_cost_matrices = _EconomyPriorCostView(cost_matrices, present_classes)
    trigger.cost_matrices = fit_cost_matrices
    trigger.timestamps = np.sort(times.copy())
    economy_globals: dict[str, Any] | None = None
    original_confusion: Any | None = None
    if type(trigger).__name__ == "EconomyGamma":
        economy_globals = trigger._get_confusion_matrices.__globals__
        original_confusion = economy_globals["confusion_matrix"]
        economy_globals["confusion_matrix"] = lambda y_true, y_pred, **kwargs: (
            _confusion_matrix_allow_empty(
                original_confusion, y_true, y_pred, **kwargs
            )
        )
    try:
        trigger._fit(values, targets)
    finally:
        if economy_globals is not None:
            economy_globals["confusion_matrix"] = original_confusion
        trigger.cost_matrices = cost_matrices
    return trigger


def fit_official_trigger(
    name: str,
    source: Path,
    posterior: np.ndarray,
    labels: np.ndarray,
    timestamps: np.ndarray | list[int],
    cost: float,
    *,
    intervals: int = 5,
    seed: int = 42,
) -> Any:
    """Fit one official ``ml_edm`` trigger to cached validation posteriors."""

    values = validate_posteriors(posterior)
    targets = np.asarray(labels)
    times = np.asarray(timestamps, dtype=np.int64)
    if targets.shape != (len(values),) or (targets < 0).any():
        raise ValueError("trigger fitting requires one known label per validation sample")
    if (targets >= values.shape[2]).any() or len(np.unique(targets)) < 2:
        raise ValueError("validation labels must identify at least two valid posterior classes")
    if times.shape != (values.shape[1],):
        raise ValueError("timestamps must match the posterior time dimension")
    if cost < 0:
        raise ValueError("cost must be non-negative")

    classes, cost_matrices_class = load_ml_edm(source)
    if name not in classes:
        raise ValueError(f"unknown trigger {name!r}; choose from {sorted(classes)}")
    kwargs: dict[str, Any] = {"timestamps": times}
    if name == "teaser":
        kwargs.update(objective="cost", n_jobs=1)
    elif name == "economy":
        kwargs.update(nb_intervals=intervals, random_state=seed, n_jobs=1)
    elif name == "calimera":
        kwargs.update(n_jobs=1)
    trigger = classes[name](**kwargs)

    # CostMatrices applies alpha to classification and (1-alpha) to delay.
    # Doubling both inputs with alpha=.5 gives exactly 0/1 loss + cost*time.
    cost_matrices = cost_matrices_class(
        timestamps=times,
        n_classes=values.shape[2],
        misclf_cost=2.0,
        delay_cost=list(2.0 * cost * np.arange(len(times))),
        alpha=0.5,
    )
    _validate_cost_matrix_contract(
        cost_matrices, values.shape[2], len(times), cost
    )
    # Upstream BaseTriggerModel.fit infers ``classes_`` only from observed
    # validation labels.  Crop splits can legitimately omit a few source
    # classes while the frozen classifier posterior retains the full output
    # space.  Initialize the same upstream state explicitly so all trigger
    # internals see the classifier's fixed class dimension; then call the
    # official protected fit implementation unchanged.  Dropping posterior
    # columns or injecting fabricated labelled examples would change the task.
    return _fit_with_fixed_output_classes(
        trigger, values, targets, times, cost_matrices
    )
