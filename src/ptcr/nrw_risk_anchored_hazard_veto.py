#!/usr/bin/env python3
"""Risk-anchored counterfactual hazard veto (RACV).

For every risk limit, RACV starts from exactly the matched vanilla-HSC
operating point and may only hold its proposal for one cutoff.  It never swaps
in a more aggressive HSC threshold.  Consequently its wrong trajectory is a
pointwise subset of the matched baseline wrong trajectory, independently of
hazard-score calibration or target shift; learning affects utility only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import FEATURE_NAMES, _monotone_project, aggregate_metrics, build_geometry, fit_probe, predict_probe, trajectory_metrics_per_parcel
from .evaluate_nrw_b0 import _oof_metrics, build_nrw_features, build_official_hierarchy, history_posterior, select_history_lambda, softmax, train_transition_matrix
from .nrw_b0_utils import git_commit, sha256_file
from .nrw_epistemic_hazard_veto import EPISTEMIC_FEATURE_NAMES, _load_aligned, epistemic_features
from .nrw_hazard_veto import _candidate_score_thresholds, _veto_delta, route_perfect_hold, select_reference_theta
from .nrw_matched_risk_baselines import evaluate_choices, paired_block_bootstrap, score_frontier
from .nrw_stateful_veto import MATCHED_RISK_GRID
from .strong_baselines_cache import hsc_independent_grid


FIT_ROLES = ("train", "evaluation")
CALIBRATION_ROLE = "selection"


def route_shadow_hold(
    independent: np.ndarray, hold_mask: np.ndarray, geo: dict[str, np.ndarray],
) -> np.ndarray:
    """Hold published output while proposals follow the frozen baseline shadow.

    Every accepted proposal is a node the matched vanilla trajectory would have
    published at that cutoff.  The held output is an ancestor of that proposal,
    hence the publisher stays irreversible and cannot become wrong where the
    matched baseline is correct.
    """
    baseline = _monotone_project(np.asarray(independent, dtype=np.int64), geo)
    mask = np.asarray(hold_mask, dtype=bool)
    if baseline.shape != mask.shape:
        raise ValueError("independent and hold_mask shapes differ")
    held = np.zeros(len(baseline), dtype=np.int64)
    result = np.empty_like(baseline)
    for cutoff in range(baseline.shape[1]):
        held = np.where(mask[:, cutoff], held, baseline[:, cutoff])
        result[:, cutoff] = held
    return result


def shadow_hazard_targets(
    independent: np.ndarray, labels: np.ndarray, geo: dict[str, np.ndarray],
) -> np.ndarray:
    baseline = _monotone_project(np.asarray(independent, dtype=np.int64), geo)
    return ~geo["desc"][baseline, np.asarray(labels, dtype=np.int64)[:, None]]


def score_shadow_frontier(
    scores: np.ndarray, independent: np.ndarray, labels: np.ndarray,
    previous: np.ndarray, reference: dict[str, np.ndarray], geo: dict[str, np.ndarray],
) -> list[dict[str, float]]:
    rows = []
    for threshold in _candidate_score_thresholds(scores, np.ones_like(scores, dtype=bool)):
        mask = scores >= threshold
        trajectory = route_shadow_hold(independent, mask, geo)
        delta, _ = _veto_delta(trajectory, labels, previous, reference, geo)
        if delta["mean_wrong_delta"] > 1e-10:
            raise AssertionError("shadow hold violated pointwise wrong monotonicity")
        rows.append({
            "threshold": float(threshold), "veto_rate": float(mask.mean()), **delta,
        })
    return rows


def evaluate_shadow_choice(
    choice: dict[str, Any], scores: np.ndarray, history: np.ndarray,
    labels: np.ndarray, previous: np.ndarray, blocks: np.ndarray,
    hierarchy: Any, geo: dict[str, np.ndarray],
) -> dict[str, Any]:
    independent = hsc_independent_grid(
        hierarchy, history, np.asarray([float(choice["baseline_theta"])]))[0]
    baseline_trajectory = _monotone_project(independent, geo)
    baseline_per = trajectory_metrics_per_parcel(baseline_trajectory, labels, geo)
    if choice["source"] == "vanilla_hsc":
        method_trajectory = baseline_trajectory
        veto = np.zeros_like(baseline_trajectory, dtype=bool)
    else:
        veto = scores >= float(choice["veto_threshold"])
        method_trajectory = route_shadow_hold(independent, veto, geo)
    method_per = trajectory_metrics_per_parcel(method_trajectory, labels, geo)
    aucst = method_per["aucst"] - baseline_per["aucst"]
    wrong = method_per["mean_wrong"] - baseline_per["mean_wrong"]
    if np.any(wrong > 1e-12):
        raise AssertionError("shadow policy created parcel-level wrong")
    same = np.asarray(previous) == np.asarray(labels)
    return {
        **choice,
        "target_baseline": aggregate_metrics(baseline_per),
        "target_method": aggregate_metrics(method_per),
        "target_aucst_delta": float(aucst.mean()),
        "target_wrong_delta": float(wrong.mean()),
        "target_veto_rate": float(veto.mean()),
        "target_aucst_block_bootstrap": paired_block_bootstrap(aucst, blocks),
        "target_strata": {
            name: {
                "n": int(mask.sum()),
                "baseline": aggregate_metrics({key: value[mask] for key, value in baseline_per.items()}),
                "method": aggregate_metrics({key: value[mask] for key, value in method_per.items()}),
                "aucst_delta": float(aucst[mask].mean()),
                "wrong_delta": float(wrong[mask].mean()),
            }
            for name, mask in (("previous_same", same), ("rotation", ~same)) if mask.any()
        },
    }


def select_risk_anchored_choice(
    hsc_frontier: list[dict[str, float]],
    veto_frontier: list[dict[str, float]],
    risk: float,
) -> dict[str, Any]:
    feasible_hsc = [row for row in hsc_frontier if row["mean_wrong"] <= risk + 1e-12]
    if not feasible_hsc:
        raise RuntimeError(f"no vanilla HSC point satisfies risk={risk}")
    baseline = max(feasible_hsc, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]))
    # route_hold at the identical theta cannot create a new wrong state.  Keep a
    # tiny numerical tolerance here as an executable assertion of that property.
    safe = [row for row in veto_frontier if row["mean_wrong_delta"] <= 1e-10]
    best = max(safe, key=lambda row: (row["aucst_delta"], -row["veto_rate"], row["threshold"]))
    use = best["aucst_delta"] > 1e-12
    method = {
        "aucst": baseline["aucst"] + (best["aucst_delta"] if use else 0.0),
        "mean_wrong": baseline["mean_wrong"] + (best["mean_wrong_delta"] if use else 0.0),
        "early_aucst": baseline["early_aucst"] + (best["early_aucst_delta"] if use else 0.0),
        "early_wrong": baseline["early_wrong"] + (best["early_wrong_delta"] if use else 0.0),
    }
    return {
        "risk_limit": risk,
        "source": "risk_anchored_hazard" if use else "vanilla_hsc",
        "baseline_theta": baseline["theta"],
        "anchor_theta": baseline["theta"],
        "veto_threshold": best["threshold"] if use else None,
        "selection_baseline": baseline,
        "selection_method": method if use else baseline,
        "selection_aucst_delta": best["aucst_delta"] if use else 0.0,
        "selection_wrong_delta": best["mean_wrong_delta"] if use else 0.0,
    }


def run_configuration(
    paths: list[Path], hierarchy: Any, split: str, device: torch.device,
    proposal_mode: str = "shadow",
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
    geo = build_geometry(hierarchy)
    hsc = select_reference_theta(history[calibration], labels[calibration], hierarchy, geo)
    base = build_nrw_features(history, current, previous + 1, hierarchy)
    epi = epistemic_features(current_members, history_members, previous)
    features = np.concatenate([base, epi], axis=-1)
    choices: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    target_scores: dict[str, np.ndarray] = {}
    for risk in MATCHED_RISK_GRID:
        risk_key = f"{risk:.2f}"
        feasible = [row for row in hsc["frontier"] if row["mean_wrong"] <= risk + 1e-12]
        baseline = max(feasible, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]))
        theta = float(baseline["theta"])
        independent = hsc_independent_grid(hierarchy, history, np.asarray([theta]))[0]
        if proposal_mode == "shadow":
            fit_targets = shadow_hazard_targets(independent[fit], labels[fit], geo)
            calibration_targets = shadow_hazard_targets(
                independent[calibration], labels[calibration], geo)
        elif proposal_mode == "stateful":
            fit_targets = route_perfect_hold(independent[fit], labels[fit], geo)[1]
            calibration_targets = route_perfect_hold(
                independent[calibration], labels[calibration], geo)[1]
        else:
            raise ValueError(f"unknown proposal mode: {proposal_mode}")
        model, mean, scale = fit_probe(
            features[fit].reshape(-1, features.shape[-1]),
            fit_targets.reshape(-1).astype(np.float32), device,
        )
        calibration_scores = predict_probe(
            model, features[calibration].reshape(-1, features.shape[-1]), mean, scale, device,
        ).reshape((-1, features.shape[1]))
        scores = predict_probe(
            model, features[target].reshape(-1, features.shape[-1]), mean, scale, device,
        ).reshape((-1, features.shape[1]))
        reference_per = trajectory_metrics_per_parcel(
            _monotone_project(independent[calibration], geo), labels[calibration], geo)
        if proposal_mode == "shadow":
            frontier = score_shadow_frontier(
                calibration_scores, independent[calibration], labels[calibration],
                previous[calibration], reference_per, geo)
        else:
            frontier = score_frontier(
                calibration_scores, independent[calibration], labels[calibration],
                previous[calibration], reference_per, geo)
        choices[risk_key] = select_risk_anchored_choice(hsc["frontier"], frontier, risk)
        target_scores[risk_key] = scores
        diagnostics[risk_key] = {
            "theta": theta,
            "fit_hazard_prevalence": float(fit_targets.mean()),
            "calibration_hazard_metrics": _oof_metrics(
                calibration_targets, np.ones_like(calibration_targets, dtype=bool),
                calibration_scores),
        }
    # evaluate_choices expects one score tensor for all risk points; RACV fits a
    # risk-specific hazard model, so evaluate each frozen choice separately.
    evaluated = {}
    for risk_key, choice in choices.items():
        if proposal_mode == "shadow":
            evaluated[risk_key] = evaluate_shadow_choice(
                choice, target_scores[risk_key], history[target], labels[target],
                previous[target], blocks[target], hierarchy, geo)
        else:
            evaluated[risk_key] = evaluate_choices(
                {risk_key: choice}, target_scores[risk_key], history[target], labels[target],
                previous[target], blocks[target], hierarchy, geo)[risk_key]
        if proposal_mode == "shadow" and evaluated[risk_key]["target_wrong_delta"] > 1e-10:
            raise AssertionError(
                f"risk-anchored veto increased wrong at {risk_key}: "
                f"{evaluated[risk_key]['target_wrong_delta']}"
            )
    return {
        "split": split,
        "proposal_mode": proposal_mode,
        "fit_roles": list(FIT_ROLES),
        "calibration_role": CALIBRATION_ROLE,
        "n_fit": int(fit.sum()), "n_calibration": int(calibration.sum()),
        "n_target": int(target.sum()), "lambda": lam,
        "feature_names": list(FEATURE_NAMES + EPISTEMIC_FEATURE_NAMES),
        "risk_diagnostics": diagnostics,
        "matched_risk_choices": choices,
        "matched_risk_target": evaluated,
        "provenance": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    packed = json.loads((Path(args.packed_root) / "nrw_b0_full.json").read_text())
    official = json.loads(Path(args.tree).read_text())
    hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
    device = torch.device(args.device)
    configurations = {}
    for kind in args.kinds.split(","):
        paths = [Path(args.model_root) / f"nrw_b0_{kind}_s2_seed{seed}_prefix_logits.npz"
                 for seed in (0, 7, 42)]
        print(f"RACV {kind}", flush=True)
        configurations[kind] = run_configuration(
            paths, hierarchy, args.split, device, args.proposal_mode)
    payload = {
        "schema_version": 1,
        "experiment": f"risk-anchored counterfactual hazard veto ({args.proposal_mode})",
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
    ap.add_argument("--proposal-mode", choices=("shadow", "stateful"), default="shadow")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
