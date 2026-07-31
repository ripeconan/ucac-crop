#!/usr/bin/env python3
"""Source-refit counterfactual hazard veto with disjoint calibration blocks.

The original development screen trained the hazard probe on the 15 calibration
blocks themselves via OOF.  That is valid for a screen but wastes most source
labels at deployment.  Here the probe is fitted on the source train + former
evaluation blocks; the southern selection blocks remain disjoint and are used
only for the HSC/veto operating point.  The final probe is never refitted after
that calibration, so its score scale and selected threshold stay aligned.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import FEATURE_NAMES, _monotone_project, build_geometry, fit_probe, predict_probe, trajectory_metrics_per_parcel
from .evaluate_nrw_b0 import _oof_metrics, build_nrw_features, build_official_hierarchy, history_posterior, select_history_lambda, softmax, train_transition_matrix
from .nrw_b0_utils import git_commit, sha256_file
from .nrw_epistemic_hazard_veto import EPISTEMIC_FEATURE_NAMES, _load_aligned, epistemic_features
from .nrw_hazard_veto import route_perfect_hold, select_reference_theta
from .nrw_matched_risk_baselines import evaluate_choices, score_frontier, select_family
from .strong_baselines_cache import hsc_independent_grid


FIT_ROLES = ("train", "evaluation")
CALIBRATION_ROLE = "selection"


def run_configuration(
    paths: list[Path], hierarchy: Any, split: str, device: torch.device,
) -> dict[str, Any]:
    caches, reference = _load_aligned(paths)
    labels = reference["labels"].astype(np.int64)
    previous = reference["previous_labels"].astype(np.int64)
    roles = reference["roles"].astype(str)
    blocks = reference["blocks"].astype(str)
    current_members = np.stack([softmax(cache["logits"]) for cache in caches])
    current = current_members.mean(axis=0)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lam = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(current, previous, transition, lam["lambda_star"])
    history_members = np.stack([
        history_posterior(member, previous, transition, lam["lambda_star"])
        for member in current_members
    ])
    fit = np.isin(roles, FIT_ROLES)
    calibration = roles == CALIBRATION_ROLE
    target = roles == split
    if fit.sum() == 0 or calibration.sum() == 0 or target.sum() == 0:
        raise AssertionError("fit, calibration, and target roles must all be non-empty")
    geo = build_geometry(hierarchy)
    theta = select_reference_theta(history[calibration], labels[calibration], hierarchy, geo)
    anchor_theta = float(theta["chosen"]["theta"])
    independent = hsc_independent_grid(hierarchy, history, np.asarray([anchor_theta]))[0]
    fit_targets = route_perfect_hold(independent[fit], labels[fit], geo)[1]
    calibration_targets = route_perfect_hold(
        independent[calibration], labels[calibration], geo)[1]
    base = build_nrw_features(history, current, previous + 1, hierarchy)
    epi = epistemic_features(current_members, history_members, previous)
    features = np.concatenate([base, epi], axis=-1)
    fit_rows = features[fit].reshape(-1, features.shape[-1])
    model, mean, scale = fit_probe(fit_rows, fit_targets.reshape(-1).astype(np.float32), device)
    calibration_scores = predict_probe(
        model, features[calibration].reshape(-1, features.shape[-1]), mean, scale, device
    ).reshape((-1, features.shape[1]))
    target_scores = predict_probe(
        model, features[target].reshape(-1, features.shape[-1]), mean, scale, device
    ).reshape((-1, features.shape[1]))
    calibration_reference = trajectory_metrics_per_parcel(
        _monotone_project(independent[calibration], geo), labels[calibration], geo)
    frontier = score_frontier(
        calibration_scores, independent[calibration], labels[calibration],
        previous[calibration], calibration_reference, geo,
    )
    choices = select_family(theta["frontier"], theta["chosen"], frontier, "source_refit_epistemic")
    return {
        "split": split,
        "fit_roles": list(FIT_ROLES),
        "calibration_role": CALIBRATION_ROLE,
        "n_fit": int(fit.sum()),
        "n_calibration": int(calibration.sum()),
        "n_target": int(target.sum()),
        "lambda": lam,
        "anchor_theta": anchor_theta,
        "feature_names": list(FEATURE_NAMES + EPISTEMIC_FEATURE_NAMES),
        "calibration_hazard_metrics": _oof_metrics(
            calibration_targets, np.ones_like(calibration_targets, dtype=bool), calibration_scores),
        "matched_risk_choices": choices,
        "matched_risk_target": evaluate_choices(
            choices, target_scores, history[target], labels[target], previous[target],
            blocks[target], hierarchy, geo),
        "provenance": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    packed = json.loads((Path(args.packed_root) / "nrw_b0_full.json").read_text())
    official = json.loads(Path(args.tree).read_text())
    hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
    device = torch.device(args.device)
    configurations = {}
    for kind in args.kinds.split(","):
        paths = [
            Path(args.model_root) / f"nrw_b0_{kind}_s2_seed{seed}_prefix_logits.npz"
            for seed in (0, 7, 42)
        ]
        print(f"source-refit hazard {kind}", flush=True)
        configurations[kind] = run_configuration(paths, hierarchy, args.split, device)
    payload = {
        "schema_version": 1,
        "experiment": "source-refit epistemic counterfactual hazard veto",
        "scope": f"{args.split.upper()}_DEVELOPMENT_OR_CONFIRMATION",
        "configurations": configurations,
        "provenance": {"code_commit": git_commit(), "code_sha256": sha256_file(__file__)},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--packed-root", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=("holdout", "external"), required=True)
    ap.add_argument("--kinds", default="full")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
