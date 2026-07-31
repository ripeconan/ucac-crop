"""Mechanism diagnosis for a failed paired TFPR source-only pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.confusion_tree import load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout, first_passage_objective
from ptcr.train_catcrops_baseline import MONTH_ENDS
from ptcr.train_catcrops_first_passage import (
    _select_hsc_threshold,
    _softmax,
    _trajectory_for_threshold,
    _trajectory_metrics,
)
from ptcr.tseg import per_sample_aucst_hierarchical


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as artifact:
        return {key: np.asarray(artifact[key]) for key in artifact.files}


def _paired_aucst(
    hierarchy: Any,
    control_posterior: np.ndarray,
    tfpr_posterior: np.ndarray,
    labels: np.ndarray,
    control_threshold: float,
    tfpr_threshold: float,
) -> dict[str, float]:
    control_trajectory = _trajectory_for_threshold(
        hierarchy, control_posterior, control_threshold
    )
    tfpr_trajectory = _trajectory_for_threshold(hierarchy, tfpr_posterior, tfpr_threshold)
    control_aucst = per_sample_aucst_hierarchical(
        hierarchy, control_trajectory, labels, list(MONTH_ENDS)
    )
    tfpr_aucst = per_sample_aucst_hierarchical(
        hierarchy, tfpr_trajectory, labels, list(MONTH_ENDS)
    )
    delta = tfpr_aucst - control_aucst
    return {
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "q05": float(np.quantile(delta, 0.05)),
        "q95": float(np.quantile(delta, 0.95)),
        "positive_rate": float((delta > 0).mean()),
        "negative_rate": float((delta < 0).mean()),
        "nonzero_rate": float((delta != 0).mean()),
    }


def _branch_diagnosis(
    layout: TreeBranchLayout,
    posterior: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    values = torch.from_numpy(np.asarray(posterior, dtype=np.float32))
    targets = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    margins, active, _ = layout.branch_margins(values, targets)
    mask = active[:, None].expand_as(margins)
    fp = first_passage_objective(
        values,
        targets,
        layout,
        cutoff_fractions=torch.as_tensor(MONTH_ENDS, dtype=torch.float32)
        / float(MONTH_ENDS[-1]),
    )
    per_cutoff_mean: list[float] = []
    per_cutoff_negative: list[float] = []
    for cutoff in range(margins.shape[1]):
        selected = margins[:, cutoff].masked_select(active)
        per_cutoff_mean.append(float(selected.mean()))
        per_cutoff_negative.append(float((selected < 0).float().mean()))
    return {
        "first_passage_surrogate": float(fp.first_passage),
        "reversal_surrogate": float(fp.reversal),
        "soft_information": float(fp.soft_information),
        "mean_margin": float(margins.masked_select(mask).mean()),
        "per_cutoff_mean_margin": per_cutoff_mean,
        "per_cutoff_negative_margin_rate": per_cutoff_negative,
    }


def diagnose_pair(
    control_cache: dict[str, np.ndarray],
    tfpr_cache: dict[str, np.ndarray],
    hierarchy: Any,
    *,
    risk_limit: float = 0.08,
) -> dict[str, Any]:
    for split in ("selection", "evaluation"):
        key = f"{split}_labels"
        if not np.array_equal(control_cache[key], tfpr_cache[key]):
            raise ValueError(f"paired labels differ for {split}")
    control_selection = _softmax(control_cache["selection_logits"])
    tfpr_selection = _softmax(tfpr_cache["selection_logits"])
    selection_labels = control_cache["selection_labels"].astype(np.int64)
    control_threshold, _ = _select_hsc_threshold(
        hierarchy, control_selection, selection_labels, risk_limit=risk_limit
    )
    tfpr_threshold, _ = _select_hsc_threshold(
        hierarchy, tfpr_selection, selection_labels, risk_limit=risk_limit
    )

    control_eval = _softmax(control_cache["evaluation_logits"])
    tfpr_eval = _softmax(tfpr_cache["evaluation_logits"])
    labels = control_cache["evaluation_labels"].astype(np.int64)
    thresholds = sorted({control_threshold, tfpr_threshold})
    common_thresholds: dict[str, Any] = {}
    for threshold in thresholds:
        control_metrics = _trajectory_metrics(
            hierarchy, control_eval, labels, threshold
        )
        tfpr_metrics = _trajectory_metrics(hierarchy, tfpr_eval, labels, threshold)
        common_thresholds[str(threshold)] = {
            "control": control_metrics,
            "tfpr": tfpr_metrics,
            "tfpr_minus_control": {
                "aucst": tfpr_metrics["aucst"] - control_metrics["aucst"],
                "wrong": tfpr_metrics["wrong"] - control_metrics["wrong"],
            },
            "paired_aucst": _paired_aucst(
                hierarchy,
                control_eval,
                tfpr_eval,
                labels,
                threshold,
                threshold,
            ),
        }

    layout = TreeBranchLayout(hierarchy)
    control_branch = _branch_diagnosis(layout, control_eval, labels)
    tfpr_branch = _branch_diagnosis(layout, tfpr_eval, labels)
    leaf_control = (control_cache["evaluation_logits"].argmax(-1) == labels[:, None]).mean(0)
    leaf_tfpr = (tfpr_cache["evaluation_logits"].argmax(-1) == labels[:, None]).mean(0)
    return {
        "step": "tfpr_source_only_failure_mechanism_diagnosis",
        "selected_thresholds": {
            "control": control_threshold,
            "tfpr": tfpr_threshold,
        },
        "own_selected_paired_aucst": _paired_aucst(
            hierarchy,
            control_eval,
            tfpr_eval,
            labels,
            control_threshold,
            tfpr_threshold,
        ),
        "common_thresholds": common_thresholds,
        "branch_surrogate": {
            "control": control_branch,
            "tfpr": tfpr_branch,
            "tfpr_minus_control": {
                "first_passage_surrogate": (
                    tfpr_branch["first_passage_surrogate"]
                    - control_branch["first_passage_surrogate"]
                ),
                "reversal_surrogate": (
                    tfpr_branch["reversal_surrogate"]
                    - control_branch["reversal_surrogate"]
                ),
                "mean_margin": tfpr_branch["mean_margin"] - control_branch["mean_margin"],
                "soft_information": (
                    tfpr_branch["soft_information"] - control_branch["soft_information"]
                ),
            },
        },
        "per_cutoff_leaf_accuracy": {
            "control": leaf_control.tolist(),
            "tfpr": leaf_tfpr.tolist(),
            "delta": (leaf_tfpr - leaf_control).tolist(),
        },
        "interpretation_rule": {
            "surrogate_mismatch": (
                "TFPR improves its smooth first-passage surrogate but not the hard negative-margin "
                "rate or common-threshold HSC frontier"
            ),
            "threshold_only": (
                "own-selected AUCST improves but both common-threshold AUCST deltas are non-positive"
            ),
            "broad_representation_gain": (
                "common-threshold AUCST and true-branch margins both improve materially"
            ),
        },
        "target_data_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-cache", type=Path, required=True)
    parser.add_argument("--tfpr-cache", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hierarchy, _ = load_tree_artifact(args.tree_artifact)
    result = diagnose_pair(
        _load_cache(args.control_cache), _load_cache(args.tfpr_cache), hierarchy
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
