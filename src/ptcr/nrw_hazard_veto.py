#!/usr/bin/env python3
"""Development screen for a risk-controlled hierarchical hazard veto.

The failed NRW B0 action was a permanent switch from a history posterior to a
weaker current-only expert.  This module studies a different action: when the
next irreversible hierarchical publication is hazardous, keep the last safe
node for one cutoff and reconsider at the next cutoff.  The screen is deliberately
selection-only by default and does not fit a deployable probe yet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import (
    FEATURE_NAMES,
    N_CUTOFFS,
    RISK_LIMIT,
    THETA_GRID,
    _monotone_project,
    _monotone_step,
    _rows_where,
    aggregate_metrics,
    build_geometry,
    compute_actionable,
    fit_probe,
    predict_probe,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from .evaluate_nrw_b0 import (
    ARMS,
    KINDS,
    SEEDS,
    _oof_metrics,
    block_folds,
    build_official_hierarchy,
    build_nrw_features,
    history_posterior,
    select_history_lambda,
    softmax,
    train_transition_matrix,
)
from .nrw_b0_utils import git_commit, sha256_file
from .strong_baselines_cache import hsc_independent_grid


# Frozen before the first screen result is read.  These retain the original N0
# notion of a material method-level improvement rather than accepting tiny gains.
H1_ORACLE_AUCST = 0.01
H1_ORACLE_WRONG = 0.0
H1_MIN_SEEDS = 2
V1_PROBE_AUCST = 0.005
V1_ORACLE_RECOVERY = 0.50
V1_STABLE_AUCST = -0.005
V1_REQUIRED_SEEDS = 3

SINGLE_STREAM_FEATURES = (
    "h_top1_mass", "h_margin", "h_entropy", "h_argmax_stable",
    "prev_crop_prob_h", "prev_crop_prob_decline_h",
    "h_branch_mass_erosion", "cutoff_time",
)


def route_hold(
    history_independent: np.ndarray,
    hold_mask: np.ndarray,
    geo: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply a label-free one-cutoff veto while preserving irreversibility."""

    independent = np.asarray(history_independent, dtype=np.int64)
    hold_mask = np.asarray(hold_mask, dtype=bool)
    if independent.shape != hold_mask.shape:
        raise ValueError("history_independent and hold_mask shapes differ")
    held = np.zeros(len(independent), dtype=np.int64)
    trajectory = np.empty_like(independent)
    for cutoff in range(independent.shape[1]):
        candidate = _monotone_step(independent[:, cutoff], held, geo)
        held = np.where(hold_mask[:, cutoff], held, candidate)
        trajectory[:, cutoff] = held
    return trajectory


def route_perfect_hold(
    history_independent: np.ndarray,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Label-aware upper bound: veto every candidate outside the true path."""

    independent = np.asarray(history_independent, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    held = np.zeros(len(independent), dtype=np.int64)
    trajectory = np.empty_like(independent)
    veto = np.zeros_like(independent, dtype=bool)
    for cutoff in range(independent.shape[1]):
        candidate = _monotone_step(independent[:, cutoff], held, geo)
        veto[:, cutoff] = ~geo["desc"][candidate, labels]
        held = np.where(veto[:, cutoff], held, candidate)
        trajectory[:, cutoff] = held
    return trajectory, veto


def route_perfect_three_action(
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Upper bound over accept history / take current / hold.

    At each cutoff the most informative correct legal candidate is selected.
    This is label-aware and is only an action-space ceiling, never a deployable
    result.
    """

    history = np.asarray(history_independent, dtype=np.int64)
    current = np.asarray(current_independent, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    held = np.zeros(len(history), dtype=np.int64)
    trajectory = np.empty_like(history)
    action = np.zeros_like(history, dtype=np.int8)  # 0 hold, 1 history, 2 current
    rows = np.arange(len(history))
    for cutoff in range(history.shape[1]):
        h_candidate = _monotone_step(history[:, cutoff], held, geo)
        c_candidate = _monotone_step(current[:, cutoff], held, geo)
        h_ok = geo["desc"][h_candidate, labels]
        c_ok = geo["desc"][c_candidate, labels]
        h_info = np.where(h_ok, geo["info"][h_candidate], -1.0)
        c_info = np.where(c_ok, geo["info"][c_candidate], -1.0)
        take_h = h_ok & (h_info >= c_info) & (h_info > geo["info"][held])
        take_c = c_ok & (c_info > h_info) & (c_info > geo["info"][held])
        held = np.where(take_h, h_candidate, np.where(take_c, c_candidate, held))
        action[:, cutoff] = np.where(take_h, 1, np.where(take_c, 2, 0))
        trajectory[:, cutoff] = held
        if not np.all(geo["desc"][held, labels]):
            raise AssertionError(f"three-action oracle left true path at cutoff {cutoff}")
        _ = rows
    return trajectory, action


def select_reference_theta(
    posterior: np.ndarray,
    labels: np.ndarray,
    hierarchy: Any,
    geo: dict[str, np.ndarray],
    risk_limit: float = RISK_LIMIT,
) -> dict[str, Any]:
    """Selection-only HSC operating point, independent of the new action."""

    grid = hsc_independent_grid(hierarchy, posterior, THETA_GRID)
    frontier = []
    for index, theta in enumerate(THETA_GRID):
        trajectory = _monotone_project(grid[index], geo)
        aggregate = aggregate_metrics(
            trajectory_metrics_per_parcel(trajectory, labels, geo))
        frontier.append({"theta": float(theta), **aggregate})
    feasible = [row for row in frontier if row["mean_wrong"] <= risk_limit + 1e-12]
    if not feasible:
        raise RuntimeError("no reference theta satisfies the frozen risk limit")
    chosen = max(feasible, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]))
    return {"chosen": chosen, "frontier": frontier}


def _delta(candidate: dict[str, np.ndarray], reference: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        key + "_delta": float(np.mean(candidate[key] - reference[key]))
        for key in ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")
    }


def _veto_delta(
    trajectory: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    reference: dict[str, np.ndarray],
    geo: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    per = trajectory_metrics_per_parcel(trajectory, labels, geo)
    delta = _delta(per, reference)
    stable = previous_same_mask(previous + 1, labels)
    delta["stable_aucst_delta"] = float(
        np.mean(per["aucst"][stable] - reference["aucst"][stable]))
    delta["stable_early_aucst_delta"] = float(
        np.mean(per["early_aucst"][stable] - reference["early_aucst"][stable]))
    return delta, per


def _candidate_score_thresholds(scores: np.ndarray, at_risk: np.ndarray) -> list[float]:
    """Label-free empirical score grid plus an explicit never-veto sentinel."""

    values = np.asarray(scores, dtype=np.float64)[np.asarray(at_risk, dtype=bool)]
    if values.size == 0:
        return [float("inf")]
    quantiles = np.linspace(0.0, 1.0, 201, dtype=np.float64)[1:-1]
    thresholds = np.unique(np.quantile(values, quantiles)).tolist()
    thresholds.append(float(np.nextafter(values.max(), np.inf)))
    return [float(value) for value in thresholds]


def select_veto_threshold(
    scores: np.ndarray,
    at_risk: np.ndarray,
    history_independent: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    reference: dict[str, np.ndarray],
    geo: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Choose a selection-only veto threshold by frozen safety/utility rules."""

    frontier = []
    for threshold in _candidate_score_thresholds(scores, at_risk):
        mask = np.asarray(scores) >= threshold
        trajectory = route_hold(history_independent, mask, geo)
        delta, _ = _veto_delta(trajectory, labels, previous, reference, geo)
        frontier.append({
            "threshold": threshold,
            "veto_rate": float(mask.mean()),
            **delta,
        })
    feasible = [
        row for row in frontier
        if row["mean_wrong_delta"] <= 1e-12
        and row["stable_aucst_delta"] >= V1_STABLE_AUCST
    ]
    if not feasible:
        raise RuntimeError("never-veto should always make the veto frontier feasible")
    chosen = max(
        feasible,
        key=lambda row: (row["aucst_delta"], -row["mean_wrong_delta"], row["threshold"]),
    )
    return {"chosen": chosen, "frontier": frontier}


def _fit_oof_probe(
    features: np.ndarray,
    targets: np.ndarray,
    at_risk: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    scores = np.zeros(targets.shape, dtype=np.float32)
    for fold in range(5):
        train_samples = folds != fold
        valid_samples = folds == fold
        train_rows = _rows_where(at_risk, train_samples)
        train_targets = targets[train_rows].astype(np.float32)
        if train_targets.sum() == 0:
            continue
        model, mean, scale = fit_probe(features[train_rows], train_targets, device)
        valid_rows = _rows_where(np.ones_like(at_risk), valid_samples)
        scores[valid_rows] = predict_probe(
            model, features[valid_rows], mean, scale, device)
    return scores


def _fit_full_probe(
    selection_features: np.ndarray,
    selection_targets: np.ndarray,
    selection_at_risk: np.ndarray,
    target_features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    rows = _rows_where(selection_at_risk)
    targets = selection_targets[rows].astype(np.float32)
    if targets.sum() == 0:
        return np.zeros(target_features.shape[:2], dtype=np.float32)
    model, mean, scale = fit_probe(selection_features[rows], targets, device)
    return predict_probe(
        model, target_features.reshape(-1, target_features.shape[-1]), mean, scale, device
    ).reshape(target_features.shape[:2])


def probe_configuration(
    logits_path: Path,
    hierarchy: Any,
    split: str,
    device: torch.device,
    target_mode: str = "first_harm",
) -> dict[str, Any]:
    """Cross-fitted selection screen or frozen exploratory evaluation."""

    with np.load(logits_path, allow_pickle=False) as cache:
        logits = np.asarray(cache["logits"], dtype=np.float32)
        labels = np.asarray(cache["labels"], dtype=np.int64)
        previous = np.asarray(cache["previous_labels"], dtype=np.int64)
        roles = np.asarray(cache["roles"]).astype(str)
        blocks = np.asarray(cache["blocks"]).astype(str)
    current = softmax(logits)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lambda_result = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(
        current, previous, transition, float(lambda_result["lambda_star"]))
    geo = build_geometry(hierarchy)
    selection = roles == "selection"
    target = roles == split
    theta_result = select_reference_theta(
        history[selection], labels[selection], hierarchy, geo)
    theta = float(theta_result["chosen"]["theta"])
    sel_h = hsc_independent_grid(hierarchy, history[selection], np.asarray([theta]))[0]
    sel_c = hsc_independent_grid(hierarchy, current[selection], np.asarray([theta]))[0]
    sel_signals = compute_actionable(sel_h, sel_c, labels[selection], geo)
    if target_mode == "first_harm":
        hazard_target = sel_signals["prior_harm"]
        hazard_risk_set = sel_signals["at_risk_before"]
    elif target_mode == "dynamic_veto":
        # Teacher-forced safe-state target: every cutoff at which the history
        # candidate would leave the true path after all earlier ideal vetoes.
        # Unlike first_harm, this supervises the complete quarantine episode.
        _, hazard_target = route_perfect_hold(sel_h, labels[selection], geo)
        hazard_risk_set = np.ones_like(hazard_target, dtype=bool)
    else:
        raise ValueError(f"unknown target mode: {target_mode}")
    sel_features = build_nrw_features(
        history[selection], current[selection], previous[selection] + 1, hierarchy)
    folds, fold_mapping = block_folds(blocks[selection])
    target_features = build_nrw_features(
        history[target], current[target], previous[target] + 1, hierarchy)
    target_h = hsc_independent_grid(hierarchy, history[target], np.asarray([theta]))[0]
    target_reference_trajectory = _monotone_project(target_h, geo)
    target_reference = trajectory_metrics_per_parcel(
        target_reference_trajectory, labels[target], geo)

    single_indices = [FEATURE_NAMES.index(name) for name in SINGLE_STREAM_FEATURES]
    variants: dict[str, dict[str, Any]] = {}
    learned_features = {
        "learned_single": (sel_features[..., single_indices], target_features[..., single_indices]),
        "learned_dual": (sel_features, target_features),
    }
    for name, (selection_features, destination_features) in learned_features.items():
        oof_scores = _fit_oof_probe(
            selection_features,
            hazard_target,
            hazard_risk_set,
            folds,
            device,
        )
        selected = select_veto_threshold(
            oof_scores,
            hazard_risk_set,
            sel_h,
            labels[selection],
            previous[selection],
            trajectory_metrics_per_parcel(
                _monotone_project(sel_h, geo), labels[selection], geo),
            geo,
        )
        if split == "selection":
            scores = oof_scores
        else:
            scores = _fit_full_probe(
                selection_features,
                hazard_target,
                hazard_risk_set,
                destination_features,
                device,
            )
        mask = scores >= float(selected["chosen"]["threshold"])
        trajectory = route_hold(target_h, mask, geo)
        delta, _ = _veto_delta(
            trajectory, labels[target], previous[target], target_reference, geo)
        oracle_trajectory, _ = route_perfect_hold(target_h, labels[target], geo)
        oracle_delta, _ = _veto_delta(
            oracle_trajectory, labels[target], previous[target], target_reference, geo)
        recovery = (
            delta["aucst_delta"] / oracle_delta["aucst_delta"]
            if oracle_delta["aucst_delta"] > 1e-12 else 0.0
        )
        variants[name] = {
            "selection_threshold": selected["chosen"],
            "target_delta": delta,
            "target_veto_rate": float(mask.mean()),
            "oracle_delta": oracle_delta,
            "oracle_recovery_fraction": float(recovery),
            "oof": _oof_metrics(
                hazard_target, hazard_risk_set, oof_scores),
            "passes_V1": bool(
                delta["aucst_delta"] >= V1_PROBE_AUCST
                and delta["mean_wrong_delta"] <= 0
                and delta["stable_aucst_delta"] >= V1_STABLE_AUCST
                and recovery >= V1_ORACLE_RECOVERY
            ),
        }

    # Strong non-learned comparators use the identical threshold-selection rule.
    simple_scores = {
        "confidence_veto": 1.0 - sel_features[..., FEATURE_NAMES.index("h_top1_mass")],
        "entropy_veto": sel_features[..., FEATURE_NAMES.index("h_entropy")],
        "conflict_veto": sel_features[..., FEATURE_NAMES.index("js_divergence_hc")],
    }
    simple_target_scores = {
        "confidence_veto": 1.0 - target_features[..., FEATURE_NAMES.index("h_top1_mass")],
        "entropy_veto": target_features[..., FEATURE_NAMES.index("h_entropy")],
        "conflict_veto": target_features[..., FEATURE_NAMES.index("js_divergence_hc")],
    }
    selection_reference = trajectory_metrics_per_parcel(
        _monotone_project(sel_h, geo), labels[selection], geo)
    for name, oof_scores in simple_scores.items():
        selected = select_veto_threshold(
            oof_scores,
            hazard_risk_set,
            sel_h,
            labels[selection],
            previous[selection],
            selection_reference,
            geo,
        )
        scores = oof_scores if split == "selection" else simple_target_scores[name]
        mask = scores >= float(selected["chosen"]["threshold"])
        trajectory = route_hold(target_h, mask, geo)
        delta, _ = _veto_delta(
            trajectory, labels[target], previous[target], target_reference, geo)
        variants[name] = {
            "selection_threshold": selected["chosen"],
            "target_delta": delta,
            "target_veto_rate": float(mask.mean()),
        }
    return {
        "split": split,
        "theta": theta,
        "lambda": lambda_result,
        "n_selection": int(selection.sum()),
        "n_target": int(target.sum()),
        "fold_mapping": fold_mapping,
        "target_mode": target_mode,
        "hazard_oof_prevalence": float(hazard_target[hazard_risk_set].mean()),
        "target_reference": aggregate_metrics(target_reference),
        "variants": variants,
        "provenance": {
            "logits": str(logits_path),
            "logits_sha256": sha256_file(logits_path),
            "evaluation_read": split == "evaluation",
        },
    }


def screen_configuration(
    logits_path: Path,
    hierarchy: Any,
    split: str,
) -> dict[str, Any]:
    with np.load(logits_path, allow_pickle=False) as cache:
        logits = np.asarray(cache["logits"], dtype=np.float32)
        labels = np.asarray(cache["labels"], dtype=np.int64)
        previous = np.asarray(cache["previous_labels"], dtype=np.int64)
        roles = np.asarray(cache["roles"]).astype(str)
    if logits.shape[1:] != (N_CUTOFFS, hierarchy.n_classes):
        raise AssertionError(f"unexpected logits shape: {logits.shape}")
    if split not in {"selection", "evaluation", "holdout", "external"}:
        raise ValueError("split must be selection, evaluation, holdout, or external")
    current = softmax(logits)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lambda_result = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(
        current, previous, transition, float(lambda_result["lambda_star"]))
    take = roles == split
    geo = build_geometry(hierarchy)
    theta_result = select_reference_theta(
        history[roles == "selection"], labels[roles == "selection"], hierarchy, geo)
    theta = float(theta_result["chosen"]["theta"])
    history_independent = hsc_independent_grid(
        hierarchy, history[take], np.asarray([theta]))[0]
    current_independent = hsc_independent_grid(
        hierarchy, current[take], np.asarray([theta]))[0]
    reference_trajectory = _monotone_project(history_independent, geo)
    hold_trajectory, veto = route_perfect_hold(history_independent, labels[take], geo)
    three_trajectory, action = route_perfect_three_action(
        history_independent, current_independent, labels[take], geo)
    reference = trajectory_metrics_per_parcel(reference_trajectory, labels[take], geo)
    hold = trajectory_metrics_per_parcel(hold_trajectory, labels[take], geo)
    three = trajectory_metrics_per_parcel(three_trajectory, labels[take], geo)
    return {
        "split": split,
        "lambda": lambda_result,
        "theta": theta,
        "theta_selection_chosen": theta_result["chosen"],
        "n_samples": int(take.sum()),
        "reference": aggregate_metrics(reference),
        "perfect_hold": aggregate_metrics(hold),
        "perfect_three_action": aggregate_metrics(three),
        "perfect_hold_delta": _delta(hold, reference),
        "perfect_three_action_delta": _delta(three, reference),
        "hold_event_rate": float(veto.mean()),
        "three_action_rate": {
            "hold": float((action == 0).mean()),
            "history": float((action == 1).mean()),
            "current": float((action == 2).mean()),
        },
        "provenance": {
            "logits": str(logits_path),
            "logits_sha256": sha256_file(logits_path),
            "target_split_read": split,
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    packed_meta = json.loads(
        (Path(args.packed_root) / "nrw_b0_full.json").read_text(encoding="utf-8"))
    official = json.loads(Path(args.tree).read_text(encoding="utf-8"))
    hierarchy = build_official_hierarchy(packed_meta["class_map"]["tokens"], official)
    run_kinds = tuple(args.kinds.split(",")) if args.kinds else KINDS
    run_arms = tuple(args.arms.split(",")) if args.arms else ARMS
    run_seeds = tuple(int(value) for value in args.seeds.split(",")) if args.seeds else SEEDS
    if not set(run_kinds).issubset(KINDS):
        raise ValueError(f"unsupported kinds: {run_kinds}")
    if not set(run_arms).issubset(ARMS):
        raise ValueError(f"unsupported arms: {run_arms}")
    if not set(run_seeds).issubset(SEEDS):
        raise ValueError(f"unsupported seeds: {run_seeds}")
    configurations = {}
    device = torch.device(args.device)
    for kind in run_kinds:
        for arm in run_arms:
            for seed in run_seeds:
                name = f"{kind}_{arm}_seed{seed}"
                print(f"screening {name}", flush=True)
                path = Path(args.model_root) / f"nrw_b0_{kind}_{arm}_seed{seed}_prefix_logits.npz"
                if args.mode == "oracle":
                    configurations[name] = screen_configuration(path, hierarchy, args.split)
                else:
                    configurations[name] = probe_configuration(
                        path, hierarchy, args.split, device, args.target_mode)
    pass_by_arm = {}
    for kind in run_kinds:
        for arm in run_arms:
            if args.mode == "oracle":
                values = [
                    configurations[f"{kind}_{arm}_seed{seed}"]["perfect_hold_delta"]
                    for seed in run_seeds
                ]
                pass_by_arm[f"{kind}_{arm}"] = {
                    "material_oracle_seeds": int(sum(
                        row["aucst_delta"] >= H1_ORACLE_AUCST
                        and row["mean_wrong_delta"] <= H1_ORACLE_WRONG
                        for row in values)),
                    "aucst_deltas": [row["aucst_delta"] for row in values],
                    "wrong_deltas": [row["mean_wrong_delta"] for row in values],
                }
            else:
                rows = [
                    configurations[f"{kind}_{arm}_seed{seed}"]["variants"]["learned_dual"]
                    for seed in run_seeds
                ]
                pass_by_arm[f"{kind}_{arm}"] = {
                    "V1_pass_seeds": int(sum(row["passes_V1"] for row in rows)),
                    "V1_required_seeds": V1_REQUIRED_SEEDS,
                    "aucst_deltas": [row["target_delta"]["aucst_delta"] for row in rows],
                    "wrong_deltas": [row["target_delta"]["mean_wrong_delta"] for row in rows],
                    "oracle_recovery": [row["oracle_recovery_fraction"] for row in rows],
                }
    payload = {
        "schema_version": 1,
        "experiment": f"NRW hazard-veto {args.mode} screen",
        "scope": f"{args.split.upper()}_ONLY_DEVELOPMENT_SCREEN",
        "execution_subset": {
            "kinds": list(run_kinds), "arms": list(run_arms), "seeds": list(run_seeds),
        },
        "screen_constants": {
            "H1_ORACLE_AUCST": H1_ORACLE_AUCST,
            "H1_ORACLE_WRONG": H1_ORACLE_WRONG,
            "H1_MIN_SEEDS": H1_MIN_SEEDS,
            "V1_PROBE_AUCST": V1_PROBE_AUCST,
            "V1_ORACLE_RECOVERY": V1_ORACLE_RECOVERY,
            "V1_STABLE_AUCST": V1_STABLE_AUCST,
            "V1_REQUIRED_SEEDS": V1_REQUIRED_SEEDS,
        },
        "pass_by_arm": pass_by_arm,
        "configurations": configurations,
        "provenance": {
            "code_commit": args.code_commit or git_commit(),
            "evaluator_sha256": sha256_file(__file__),
            "tree_sha256": sha256_file(args.tree),
            "target_2023_2024_read": False,
            "prior_b0_evaluation_already_read": True,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(pass_by_arm, indent=2, sort_keys=True), flush=True)
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--packed-root", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["oracle", "probe"], default="oracle")
    ap.add_argument(
        "--split",
        choices=["selection", "evaluation", "holdout", "external"],
        default="selection",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target-mode", choices=["first_harm", "dynamic_veto"],
                    default="first_harm")
    ap.add_argument("--kinds", default="", help="comma-separated subset of full,core")
    ap.add_argument("--arms", default="", help="comma-separated subset of s2,s2s1")
    ap.add_argument("--seeds", default="", help="comma-separated subset of 0,7,42")
    ap.add_argument("--code-commit", default="")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
