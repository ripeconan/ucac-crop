#!/usr/bin/env python3
"""Selection-only paired risk-frontier comparison for NRW posterior producers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .actionability_probe import THETA_GRID, _monotone_project, aggregate_metrics, build_geometry, trajectory_metrics_per_parcel
from .evaluate_nrw_b0 import build_official_hierarchy, history_posterior, select_history_lambda, softmax, train_transition_matrix
from .nrw_b0_utils import git_commit, sha256_file
from .strong_baselines_cache import hsc_independent_grid

RISK_GRID = (0.02, 0.04, 0.06, 0.08)


def load_frontier(path: Path, hierarchy) -> dict:
    with np.load(path, allow_pickle=False) as cache:
        logits = np.asarray(cache["logits"], np.float32)
        labels = np.asarray(cache["labels"], np.int64)
        previous = np.asarray(cache["previous_labels"], np.int64)
        roles = np.asarray(cache["roles"]).astype(str)
        keys = np.stack([np.asarray(cache["parcel_ids"]), np.asarray(cache["years"])], axis=1)
    current = softmax(logits)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lam = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(current, previous, transition, lam["lambda_star"])
    take = roles == "selection"
    geo = build_geometry(hierarchy)
    grid = hsc_independent_grid(hierarchy, history[take], THETA_GRID)
    frontier = []
    for index, theta in enumerate(THETA_GRID):
        trajectory = _monotone_project(grid[index], geo)
        metrics = aggregate_metrics(trajectory_metrics_per_parcel(trajectory, labels[take], geo))
        frontier.append({"theta": float(theta), **metrics})
    return {"frontier": frontier, "lambda": lam, "keys": keys[take], "labels": labels[take],
            "sha256": sha256_file(path)}


def best_at_risk(frontier: list[dict], risk: float) -> dict | None:
    feasible = [row for row in frontier if row["mean_wrong"] <= risk + 1e-12]
    return max(feasible, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"])) if feasible else None


def run(args: argparse.Namespace) -> dict:
    packed = json.loads(Path(args.packed_meta).read_text())
    official = json.loads(Path(args.tree).read_text())
    hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
    baseline = load_frontier(Path(args.baseline), hierarchy)
    candidate = load_frontier(Path(args.candidate), hierarchy)
    if not np.array_equal(baseline["keys"], candidate["keys"]):
        raise AssertionError("selection parcel-year keys differ")
    if not np.array_equal(baseline["labels"], candidate["labels"]):
        raise AssertionError("selection labels differ")
    comparisons = {}
    for risk in RISK_GRID:
        base = best_at_risk(baseline["frontier"], risk)
        cand = best_at_risk(candidate["frontier"], risk)
        comparisons[f"risk_{risk:.2f}"] = {
            "baseline": base, "candidate": cand,
            "aucst_delta": None if base is None or cand is None else cand["aucst"] - base["aucst"],
            "wrong_delta": None if base is None or cand is None else cand["mean_wrong"] - base["mean_wrong"],
        }
    base_08 = best_at_risk(baseline["frontier"], 0.08)
    cand_matched = best_at_risk(candidate["frontier"], base_08["mean_wrong"])
    payload = {
        "schema_version": 1, "scope": "SELECTION_ONLY_DEVELOPMENT",
        "comparison": comparisons,
        "candidate_at_baseline_selected_risk": {
            "risk": base_08["mean_wrong"], "baseline": base_08, "candidate": cand_matched,
            "aucst_delta": None if cand_matched is None else cand_matched["aucst"] - base_08["aucst"],
            "wrong_delta": None if cand_matched is None else cand_matched["mean_wrong"] - base_08["mean_wrong"],
        },
        "lambda": {"baseline": baseline["lambda"], "candidate": candidate["lambda"]},
        "frontiers": {"baseline": baseline["frontier"], "candidate": candidate["frontier"]},
        "provenance": {"baseline": str(args.baseline), "baseline_sha256": baseline["sha256"],
                       "candidate": str(args.candidate), "candidate_sha256": candidate["sha256"],
                       "tree_sha256": sha256_file(args.tree), "code_commit": git_commit(),
                       "target_2023_2024_read": False},
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps({"comparison": comparisons,
                      "candidate_at_baseline_selected_risk": payload["candidate_at_baseline_selected_risk"]},
                     indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(); ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True); ap.add_argument("--packed-meta", required=True)
    ap.add_argument("--tree", required=True); ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
