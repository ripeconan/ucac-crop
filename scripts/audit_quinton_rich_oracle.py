#!/usr/bin/env python3
"""Development-only rich-action oracle audit on Quinton official checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ptcr.actionability_probe import (
    RISK_LIMIT,
    THETA_GRID,
    _monotone_project,
    build_geometry,
    trajectory_metrics_per_parcel,
)
from ptcr.confusion_tree import build_confusion_tree, tree_fingerprint
from ptcr.rich_action_oracle import OracleResult, solve_rich_action_oracles
from ptcr.strong_baselines_cache import hsc_independent_grid


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    values -= values.max(axis=-1, keepdims=True)
    np.exp(values, out=values)
    values /= values.sum(axis=-1, keepdims=True)
    return values


def partition(field_ids: np.ndarray) -> np.ndarray:
    buckets = []
    for field_id in field_ids.astype(str):
        digest = hashlib.sha256(f"quinton-fast-split-v1:{field_id}".encode()).digest()
        buckets.append(int.from_bytes(digest[:8], "little") % 10)
    buckets = np.asarray(buckets)
    return np.where(buckets < 6, 0, np.where(buckets < 8, 1, 2)).astype(np.int8)


def aggregate(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    return {key: float(np.asarray(value).mean()) for key, value in metrics.items()}


def metric_delta(
    candidate: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> dict[str, float]:
    return {
        f"{key}_delta": float(np.mean(candidate[key].astype(float) - reference[key].astype(float)))
        for key in ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")
    }


def select_quinton_reference_theta(
    posterior: np.ndarray, labels: np.ndarray, hierarchy, geometry
) -> dict:
    """Same 0.08 rule with a denser high-confidence numerical grid.

    Quinton's official checkpoints are sufficiently overconfident that the
    legacy 0.01--0.99 grid misses the feasible boundary by one selection error.
    No risk tolerance is changed; only numerical coverage above 0.99 is added.
    """
    high = np.linspace(0.9901, 0.9999, 99, dtype=np.float64)
    grid_values = np.unique(np.concatenate([THETA_GRID, high]))
    nodes = hsc_independent_grid(hierarchy, posterior, grid_values)
    frontier = []
    for index, theta in enumerate(grid_values):
        trajectory = _monotone_project(nodes[index], geometry)
        per = trajectory_metrics_per_parcel(trajectory, labels, geometry)
        frontier.append(
            {
                "theta": float(theta),
                "aucst": float(per["aucst"].mean()),
                "mean_wrong": float(per["mean_wrong"].mean()),
            }
        )
    feasible = [row for row in frontier if row["mean_wrong"] <= RISK_LIMIT + 1e-12]
    if not feasible:
        raise RuntimeError("no extended reference threshold satisfies risk 0.08")
    chosen = max(feasible, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]))
    return {
        "chosen": chosen,
        "frontier": frontier,
        "risk_limit": RISK_LIMIT,
        "grid_extension_reason": "legacy theta<=0.99 missed feasibility by one selection error",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    current_npz = np.load(args.current)
    history_npz = np.load(args.history)
    for key in ("field_ids", "labels", "previous_labels", "official_folds"):
        if not np.array_equal(current_npz[key], history_npz[key]):
            raise ValueError(f"paired cache mismatch: {key}")
    field_ids = current_npz["field_ids"].astype(str)
    labels = current_npz["labels"].astype(np.int64)
    roles = partition(field_ids)
    current = softmax(current_npz["logits"])
    history = softmax(history_npz["logits"])
    train, selection, evaluation = roles == 0, roles == 1, roles == 2
    hierarchy = build_confusion_tree(current[train], labels[train], early_fraction=0.5)
    geometry = build_geometry(hierarchy)
    theta_result = select_quinton_reference_theta(
        history[selection],
        labels[selection],
        hierarchy,
        geometry,
    )
    theta = float(theta_result["chosen"]["theta"])
    solved = solve_rich_action_oracles(
        history[evaluation],
        current[evaluation],
        labels[evaluation],
        hierarchy,
        theta,
        batch_size=args.batch_size,
    )
    reference = solved["history_fixed"]["metrics_per_parcel"]
    families = {}
    for name in ("history_defer", "global_attenuation", "branch_local_attenuation"):
        row = solved[name]
        assert isinstance(row, OracleResult)
        families[name] = {
            "aggregate": aggregate(row.metrics_per_parcel),
            "versus_history": metric_delta(row.metrics_per_parcel, reference),
            "action_summary": row.action_summary,
        }
    payload = {
        "schema_version": 1,
        "experiment": "Quinton development rich-action oracle audit",
        "scope": "development_screen_only_not_confirmation",
        "n_fields": len(labels),
        "split_counts": {
            "train": int(train.sum()),
            "selection": int(selection.sum()),
            "evaluation": int(evaluation.sum()),
        },
        "theta": theta,
        "theta_selection": theta_result,
        "tree": tree_fingerprint(hierarchy),
        "reference": aggregate(reference),
        "families": families,
        "notes": [
            "Official Mmixed and Mdec are separately trained experts.",
            "Geometric interpolation is an expert-posterior action family, not an exact prior exponent identity here.",
            "The 2k/10k physical-block sample is a development speed screen.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "theta": theta,
                "reference": payload["reference"],
                "deltas": {name: row["versus_history"] for name, row in families.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
