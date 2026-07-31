"""Streaming pixel- and field-instance metrics for ZueriCrop."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def add_confusion(
    confusion: np.ndarray, target: np.ndarray, prediction: np.ndarray
) -> None:
    classes = confusion.shape[0]
    truth = np.asarray(target).reshape(-1)
    predicted = np.asarray(prediction).reshape(-1)
    valid = (truth >= 0) & (truth < classes)
    if valid.any():
        confusion += np.bincount(
            truth[valid] * classes + predicted[valid], minlength=classes * classes
        ).reshape(classes, classes)


def metrics_from_confusion(confusion: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(confusion, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or (matrix < 0).any():
        raise ValueError("confusion matrix must be square and non-negative")
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive, dtype=float), where=predicted > 0
    )
    recall = np.divide(
        true_positive, support, out=np.zeros_like(true_positive, dtype=float), where=support > 0
    )
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(precision),
        where=denominator > 0,
    )
    union = support + predicted - true_positive
    iou = np.divide(
        true_positive, union, out=np.zeros_like(true_positive, dtype=float), where=union > 0
    )
    supported = support > 0
    total = support.sum()
    return {
        "overall_accuracy": float(true_positive.sum() / total) if total else 0.0,
        "macro_f1": float(f1[supported].mean()) if supported.any() else 0.0,
        "mean_iou": float(iou[supported].mean()) if supported.any() else 0.0,
        "supported_classes": int(supported.sum()),
        "support": support.tolist(),
        "predicted_support": predicted.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "iou": iou.tolist(),
    }


class InstanceVoteAccumulator:
    """Aggregate all retained pixels of each upstream field instance equally."""

    def __init__(self, classes: int) -> None:
        self.classes = classes
        self.target_votes: dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros(classes, dtype=np.int64)
        )
        self.prediction_votes: dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros(classes, dtype=np.int64)
        )

    def update(
        self, target: np.ndarray, prediction: np.ndarray, instances: np.ndarray
    ) -> None:
        truth = np.asarray(target).reshape(-1)
        predicted = np.asarray(prediction).reshape(-1)
        instance = np.asarray(instances).reshape(-1)
        valid = (truth >= 0) & (truth < self.classes) & (instance > 0)
        if not valid.any():
            return
        truth, predicted, instance = truth[valid], predicted[valid], instance[valid]
        for identifier in np.unique(instance):
            take = instance == identifier
            self.target_votes[int(identifier)] += np.bincount(
                truth[take], minlength=self.classes
            )
            self.prediction_votes[int(identifier)] += np.bincount(
                predicted[take], minlength=self.classes
            )

    def target_tie_ids(self) -> set[int]:
        tied = set()
        for identifier, votes in self.target_votes.items():
            maximum = int(votes.max())
            if maximum > 0 and int((votes == maximum).sum()) > 1:
                tied.add(identifier)
        return tied

    def result(
        self, *, exclude_target_ids: set[int] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        matrix = np.zeros((self.classes, self.classes), dtype=np.int64)
        excluded = set() if exclude_target_ids is None else set(exclude_target_ids)
        local_ties = self.target_tie_ids()
        excluded |= local_ties
        prediction_ties = 0
        mixed_targets = 0
        dominance = []
        for identifier in sorted(self.target_votes):
            votes = self.target_votes[identifier]
            if np.count_nonzero(votes) > 1:
                mixed_targets += 1
            total = int(votes.sum())
            if total:
                dominance.append(int(votes.max()) / total)
            if identifier in excluded:
                continue
            truth = int(self.target_votes[identifier].argmax())
            prediction_votes = self.prediction_votes[identifier]
            maximum = int(prediction_votes.max())
            prediction_ties += int(maximum > 0 and int((prediction_votes == maximum).sum()) > 1)
            prediction = int(prediction_votes.argmax())
            matrix[truth, prediction] += 1
        return matrix, {
            "instances_with_modeled_pixels": len(self.target_votes),
            "mixed_target_instances": mixed_targets,
            "local_target_majority_ties": len(local_ties),
            "excluded_target_instances": len(excluded & self.target_votes.keys()),
            "eligible_instances": int(matrix.sum()),
            "prediction_vote_ties_lowest_index_break": prediction_ties,
            "median_target_majority_dominance": (
                float(np.median(dominance)) if dominance else None
            ),
            "target_rule": "global fold-wide pixel majority per gt_instance",
            "target_tie_rule": "exclude from every hierarchy-level instance metric",
        }

    def confusion(self) -> np.ndarray:
        return self.result()[0]


def rare_class_metrics(
    metrics: dict[str, Any], train_support: np.ndarray, names: list[str]
) -> dict[str, Any]:
    support = np.asarray(train_support, dtype=np.int64)
    if support.shape != (len(names),):
        raise ValueError("training support and class names disagree")
    nonzero = support[support > 0]
    if not len(nonzero):
        return {"definition": "bottom training-support quartile", "threshold": None, "classes": [], "macro_f1": 0.0}
    threshold = float(np.quantile(nonzero, 0.25, method="linear"))
    rare = np.flatnonzero((support > 0) & (support <= threshold))
    f1 = np.asarray(metrics["f1"], dtype=float)
    return {
        "definition": "bottom quartile of nonzero train-only pixel support",
        "threshold": threshold,
        "class_indices": rare.tolist(),
        "classes": [names[index] for index in rare],
        "macro_f1": float(f1[rare].mean()) if len(rare) else 0.0,
    }
