#!/usr/bin/env python3
"""State-conditioned hierarchical hazard-veto development policy.

Unlike a posterior-only error detector, this policy explicitly observes the last
published node and the legal history/current proposals from that state.  It is fit
by block-cross-fitted imitation of the perfect safe-hold trajectory, then rolled out
autoregressively without labels.  This directly instantiates the paper's
state/action distinction instead of adding another static confidence threshold.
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
    _monotone_project,
    _monotone_step,
    aggregate_metrics,
    build_geometry,
    fit_probe,
    predict_probe,
    trajectory_metrics_per_parcel,
)
from .evaluate_nrw_b0 import (
    ARMS,
    KINDS,
    SEEDS,
    _oof_metrics,
    _block_bootstrap,
    block_folds,
    build_nrw_features,
    build_official_hierarchy,
    history_posterior,
    select_history_lambda,
    softmax,
    train_transition_matrix,
)
from .nrw_b0_utils import git_commit, sha256_file
from .nrw_hazard_veto import (
    V1_ORACLE_RECOVERY,
    V1_PROBE_AUCST,
    V1_STABLE_AUCST,
    _veto_delta,
    route_perfect_hold,
    select_reference_theta,
)
from .strong_baselines_cache import hsc_independent_grid


STATE_FEATURE_NAMES = FEATURE_NAMES + (
    "held_information", "held_depth", "history_candidate_information",
    "history_information_gain", "history_candidate_mass",
    "current_candidate_information", "current_information_gain",
    "current_candidate_mass", "candidate_node_conflict", "hold_streak",
)
STATEFUL_SCORE_QUANTILES = np.linspace(0.02, 0.998, 40)
MATCHED_RISK_GRID = (0.02, 0.04, 0.06, 0.08)


def _row_subtree_mass(
    posterior: np.ndarray,
    nodes: np.ndarray,
    geo: dict[str, np.ndarray],
) -> np.ndarray:
    return np.sum(posterior * geo["desc"][nodes], axis=1)


def state_features_at_cutoff(
    base_features: np.ndarray,
    history_posterior: np.ndarray,
    current_posterior: np.ndarray,
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    held: np.ndarray,
    hold_streak: np.ndarray,
    cutoff: int,
    geo: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal policy features and legal candidates for one cutoff."""

    h_candidate = _monotone_step(history_independent[:, cutoff], held, geo)
    c_candidate = _monotone_step(current_independent[:, cutoff], held, geo)
    held_info = geo["info"][held]
    h_info = geo["info"][h_candidate]
    c_info = geo["info"][c_candidate]
    depth_denominator = max(float(np.max(geo["depth"])), 1.0)
    dynamic = np.stack([
        held_info,
        geo["depth"][held] / depth_denominator,
        h_info,
        h_info - held_info,
        _row_subtree_mass(history_posterior[:, cutoff], h_candidate, geo),
        c_info,
        c_info - held_info,
        _row_subtree_mass(current_posterior[:, cutoff], c_candidate, geo),
        (h_candidate != c_candidate).astype(np.float64),
        hold_streak / max(history_independent.shape[1] - 1, 1),
    ], axis=1)
    return np.concatenate([base_features[:, cutoff], dynamic], axis=1).astype(np.float32), h_candidate, c_candidate


def teacher_forced_examples(
    base_features: np.ndarray,
    history_posterior: np.ndarray,
    current_posterior: np.ndarray,
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Features/labels along the perfect safe held-state trajectory."""

    n, cutoffs = history_independent.shape
    held = np.zeros(n, dtype=np.int64)
    streak = np.zeros(n, dtype=np.float64)
    features = np.empty((n, cutoffs, len(STATE_FEATURE_NAMES)), dtype=np.float32)
    targets = np.zeros((n, cutoffs), dtype=bool)
    for cutoff in range(cutoffs):
        feature, h_candidate, _ = state_features_at_cutoff(
            base_features, history_posterior, current_posterior,
            history_independent, current_independent, held, streak, cutoff, geo)
        veto = ~geo["desc"][h_candidate, labels]
        features[:, cutoff] = feature
        targets[:, cutoff] = veto
        held = np.where(veto, held, h_candidate)
        streak = np.where(veto, streak + 1.0, 0.0)
    if not np.all(geo["desc"][held, labels]):
        raise AssertionError("teacher-forced veto left the true path")
    return features, targets


def rollout_policy(
    model,
    mean: np.ndarray,
    scale: np.ndarray,
    threshold: float,
    base_features: np.ndarray,
    history_posterior: np.ndarray,
    current_posterior: np.ndarray,
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    geo: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Autoregressive, label-free veto rollout from ROOT."""

    n, cutoffs = history_independent.shape
    held = np.zeros(n, dtype=np.int64)
    streak = np.zeros(n, dtype=np.float64)
    trajectory = np.empty_like(history_independent)
    vetoes = np.zeros_like(history_independent, dtype=bool)
    scores = np.zeros_like(history_independent, dtype=np.float32)
    for cutoff in range(cutoffs):
        feature, h_candidate, _ = state_features_at_cutoff(
            base_features, history_posterior, current_posterior,
            history_independent, current_independent, held, streak, cutoff, geo)
        score = predict_probe(model, feature, mean, scale, device)
        veto = score >= threshold
        held = np.where(veto, held, h_candidate)
        streak = np.where(veto, streak + 1.0, 0.0)
        trajectory[:, cutoff] = held
        vetoes[:, cutoff] = veto
        scores[:, cutoff] = score
    return trajectory, vetoes, scores


def _fit_fold_models(
    features: np.ndarray,
    targets: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
) -> tuple[list[tuple[Any, np.ndarray, np.ndarray]], np.ndarray]:
    models = []
    oof = np.zeros(targets.shape, dtype=np.float32)
    for fold in range(5):
        train = folds != fold
        valid = folds == fold
        model, mean, scale = fit_probe(
            features[train].reshape(-1, features.shape[-1]),
            targets[train].reshape(-1).astype(np.float32),
            device,
        )
        oof[valid] = predict_probe(
            model, features[valid].reshape(-1, features.shape[-1]), mean, scale, device
        ).reshape(int(valid.sum()), N_CUTOFFS)
        models.append((model, mean, scale))
    return models, oof


def select_stateful_threshold(
    models: list[tuple[Any, np.ndarray, np.ndarray]],
    oof_teacher_scores: np.ndarray,
    folds: np.ndarray,
    base_features: np.ndarray,
    history_posterior: np.ndarray,
    current_posterior: np.ndarray,
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    geo: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    reference = trajectory_metrics_per_parcel(
        _monotone_project(history_independent, geo), labels, geo)
    score_values = np.asarray(oof_teacher_scores, dtype=np.float64).reshape(-1)
    thresholds = np.unique(
        np.quantile(score_values, STATEFUL_SCORE_QUANTILES)).astype(float).tolist()
    # Teacher-forced score quantiles need not cover the autoregressive state
    # distribution.  Include a fixed high-probability grid so exposure shift
    # cannot collapse the candidate set to {over-veto, never-veto}.
    thresholds.extend(np.linspace(0.50, 0.99, 50).astype(float).tolist())
    thresholds.extend([0.995, 0.999])
    thresholds = sorted(set(thresholds))
    thresholds.append(float(np.nextafter(score_values.max(), np.inf)))  # never veto
    frontier = []
    for threshold in thresholds:
        trajectory = np.empty_like(history_independent)
        vetoes = np.zeros_like(history_independent, dtype=bool)
        for fold, (model, mean, scale) in enumerate(models):
            valid = folds == fold
            fold_trajectory, fold_vetoes, _ = rollout_policy(
                model, mean, scale, threshold,
                base_features[valid], history_posterior[valid], current_posterior[valid],
                history_independent[valid], current_independent[valid], geo, device)
            trajectory[valid] = fold_trajectory
            vetoes[valid] = fold_vetoes
        delta, _ = _veto_delta(trajectory, labels, previous, reference, geo)
        frontier.append({"threshold": threshold, "veto_rate": float(vetoes.mean()), **delta})
    feasible = [row for row in frontier
                if row["mean_wrong_delta"] <= 1e-12
                and row["stable_aucst_delta"] >= V1_STABLE_AUCST]
    chosen = max(feasible, key=lambda row: (
        row["aucst_delta"], -row["mean_wrong_delta"], row["threshold"]))
    return {"chosen": chosen, "frontier": frontier}


def select_matched_risk_family(
    hsc_frontier: list[dict[str, float]],
    anchor: dict[str, float],
    veto_frontier: list[dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """Selection-only union of vanilla HSC and anchored stateful-veto frontiers."""

    choices = {}
    for risk in MATCHED_RISK_GRID:
        hsc_feasible = [row for row in hsc_frontier if row["mean_wrong"] <= risk + 1e-12]
        if not hsc_feasible:
            raise RuntimeError(f"no vanilla HSC point satisfies risk {risk}")
        baseline = max(hsc_feasible, key=lambda row: (
            row["aucst"], -row["mean_wrong"], row["theta"]))
        veto_feasible = []
        for row in veto_frontier:
            absolute = {
                "threshold": row["threshold"], "veto_rate": row["veto_rate"],
                "aucst": anchor["aucst"] + row["aucst_delta"],
                "mean_wrong": anchor["mean_wrong"] + row["mean_wrong_delta"],
                "early_aucst": anchor["early_aucst"] + row["early_aucst_delta"],
                "early_wrong": anchor["early_wrong"] + row["early_wrong_delta"],
            }
            if absolute["mean_wrong"] <= risk + 1e-12:
                veto_feasible.append(absolute)
        best_veto = max(veto_feasible, key=lambda row: (
            row["aucst"], -row["mean_wrong"], row["threshold"])) if veto_feasible else None
        use_veto = best_veto is not None and best_veto["aucst"] > baseline["aucst"] + 1e-12
        method = best_veto if use_veto else baseline
        choices[f"{risk:.2f}"] = {
            "risk_limit": risk,
            "source": "stateful_veto" if use_veto else "vanilla_hsc",
            "baseline_theta": baseline["theta"],
            "anchor_theta": anchor["theta"],
            "veto_threshold": best_veto["threshold"] if use_veto else None,
            "selection_baseline": baseline,
            "selection_method": method,
            "selection_aucst_delta": method["aucst"] - baseline["aucst"],
            "selection_wrong_delta": method["mean_wrong"] - baseline["mean_wrong"],
        }
    return choices


def _oof_rollout(
    models: list[tuple[Any, np.ndarray, np.ndarray]],
    folds: np.ndarray,
    threshold: float,
    base_features: np.ndarray,
    history_posterior: np.ndarray,
    current_posterior: np.ndarray,
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    geo: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    trajectory = np.empty_like(history_independent)
    vetoes = np.zeros_like(history_independent, dtype=bool)
    for fold, (model, mean, scale) in enumerate(models):
        valid = folds == fold
        fold_trajectory, fold_vetoes, _ = rollout_policy(
            model, mean, scale, threshold,
            base_features[valid], history_posterior[valid], current_posterior[valid],
            history_independent[valid], current_independent[valid], geo, device)
        trajectory[valid] = fold_trajectory
        vetoes[valid] = fold_vetoes
    return trajectory, vetoes


def run_configuration(
    logits_path: Path,
    hierarchy: Any,
    split: str,
    device: torch.device,
) -> dict[str, Any]:
    with np.load(logits_path, allow_pickle=False) as cache:
        logits = np.asarray(cache["logits"], dtype=np.float32)
        labels = np.asarray(cache["labels"], dtype=np.int64)
        previous = np.asarray(cache["previous_labels"], dtype=np.int64)
        roles = np.asarray(cache["roles"]).astype(str)
        blocks = np.asarray(cache["blocks"]).astype(str)
    current = softmax(logits)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lambda_result = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(current, previous, transition, lambda_result["lambda_star"])
    geo = build_geometry(hierarchy)
    selection = roles == "selection"
    target = roles == split
    theta_result = select_reference_theta(
        history[selection], labels[selection], hierarchy, geo)
    theta = theta_result["chosen"]["theta"]
    all_h = hsc_independent_grid(hierarchy, history, np.asarray([theta]))[0]
    all_c = hsc_independent_grid(hierarchy, current, np.asarray([theta]))[0]
    all_base = build_nrw_features(history, current, previous + 1, hierarchy)
    teacher_features, teacher_targets = teacher_forced_examples(
        all_base[selection], history[selection], current[selection],
        all_h[selection], all_c[selection], labels[selection], geo)
    folds, mapping = block_folds(blocks[selection])
    models, oof = _fit_fold_models(teacher_features, teacher_targets, folds, device)
    threshold = select_stateful_threshold(
        models, oof, folds, all_base[selection], history[selection], current[selection],
        all_h[selection], all_c[selection], labels[selection], previous[selection], geo, device)
    matched_choices = select_matched_risk_family(
        theta_result["frontier"], theta_result["chosen"], threshold["frontier"])

    if split == "selection":
        trajectory, vetoes = _oof_rollout(
            models, folds, threshold["chosen"]["threshold"],
            all_base[selection], history[selection], current[selection],
            all_h[selection], all_c[selection], geo, device)
        full_model = None
    else:
        model, mean, scale = fit_probe(
            teacher_features.reshape(-1, teacher_features.shape[-1]),
            teacher_targets.reshape(-1).astype(np.float32), device)
        full_model = (model, mean, scale)
        trajectory, vetoes, _ = rollout_policy(
            model, mean, scale, threshold["chosen"]["threshold"],
            all_base[target], history[target], current[target],
            all_h[target], all_c[target], geo, device)
    reference = trajectory_metrics_per_parcel(
        _monotone_project(all_h[target], geo), labels[target], geo)
    delta, _ = _veto_delta(trajectory, labels[target], previous[target], reference, geo)
    oracle_trajectory, _ = route_perfect_hold(all_h[target], labels[target], geo)
    oracle_delta, _ = _veto_delta(
        oracle_trajectory, labels[target], previous[target], reference, geo)
    recovery = delta["aucst_delta"] / oracle_delta["aucst_delta"] if oracle_delta["aucst_delta"] > 1e-12 else 0.0

    matched_target = {}
    for risk_key, choice in matched_choices.items():
        baseline_theta = float(choice["baseline_theta"])
        baseline_independent = hsc_independent_grid(
            hierarchy, history[target], np.asarray([baseline_theta]))[0]
        baseline_trajectory = _monotone_project(baseline_independent, geo)
        baseline_per = trajectory_metrics_per_parcel(
            baseline_trajectory, labels[target], geo)
        if choice["source"] == "vanilla_hsc":
            method_trajectory = baseline_trajectory
            method_vetoes = np.zeros_like(method_trajectory, dtype=bool)
        elif split == "selection":
            method_trajectory, method_vetoes = _oof_rollout(
                models, folds, float(choice["veto_threshold"]),
                all_base[selection], history[selection], current[selection],
                all_h[selection], all_c[selection], geo, device)
        else:
            model, mean, scale = full_model
            method_trajectory, method_vetoes, _ = rollout_policy(
                model, mean, scale, float(choice["veto_threshold"]),
                all_base[target], history[target], current[target],
                all_h[target], all_c[target], geo, device)
        method_per = trajectory_metrics_per_parcel(
            method_trajectory, labels[target], geo)
        aucst_difference = method_per["aucst"] - baseline_per["aucst"]
        wrong_difference = method_per["mean_wrong"] - baseline_per["mean_wrong"]
        target_blocks = blocks[target].astype(str)
        block_ids = sorted(set(target_blocks.tolist()))
        matched_target[risk_key] = {
            **choice,
            "target_baseline": aggregate_metrics(baseline_per),
            "target_method": aggregate_metrics(method_per),
            "target_aucst_delta": float(aucst_difference.mean()),
            "target_wrong_delta": float(np.mean(wrong_difference)),
            "target_veto_rate": float(method_vetoes.mean()),
            "target_aucst_block_bootstrap": (
                _block_bootstrap(aucst_difference, blocks[target])
                if split == "evaluation" else None),
            "target_paired_block_differences": {
                block: {
                    "aucst": float(aucst_difference[target_blocks == block].mean()),
                    "mean_wrong": float(wrong_difference[target_blocks == block].mean()),
                    "n": int((target_blocks == block).sum()),
                }
                for block in block_ids
            },
        }
    return {
        "split": split, "lambda": lambda_result, "theta": float(theta),
        "selection_threshold": threshold["chosen"],
        "selection_veto_frontier": threshold["frontier"],
        "selection_hsc_frontier": theta_result["frontier"],
        "matched_risk_choices": matched_choices,
        "matched_risk_target": matched_target,
        "target_delta": delta, "oracle_delta": oracle_delta,
        "oracle_recovery_fraction": float(recovery),
        "target_veto_rate": float(vetoes.mean()),
        "oof": _oof_metrics(teacher_targets, np.ones_like(teacher_targets, bool), oof),
        "passes_V1": bool(delta["aucst_delta"] >= V1_PROBE_AUCST
                          and delta["mean_wrong_delta"] <= 0
                          and delta["stable_aucst_delta"] >= V1_STABLE_AUCST
                          and recovery >= V1_ORACLE_RECOVERY),
        "fold_mapping": mapping,
        "provenance": {"logits": str(logits_path), "logits_sha256": sha256_file(logits_path),
                       "evaluation_read": split == "evaluation"},
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    packed = json.loads((Path(args.packed_root) / "nrw_b0_full.json").read_text())
    official = json.loads(Path(args.tree).read_text())
    hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
    kinds = tuple(args.kinds.split(",")) if args.kinds else KINDS
    arms = tuple(args.arms.split(",")) if args.arms else ARMS
    seeds = tuple(map(int, args.seeds.split(","))) if args.seeds else SEEDS
    device = torch.device(args.device)
    configurations = {}
    for kind in kinds:
        for arm in arms:
            for seed in seeds:
                name = f"{kind}_{arm}_seed{seed}"
                print(f"stateful {name}", flush=True)
                path = Path(args.model_root) / f"nrw_b0_{kind}_{arm}_seed{seed}_prefix_logits.npz"
                configurations[name] = run_configuration(path, hierarchy, args.split, device)
    payload = {
        "schema_version": 1, "experiment": "state-conditioned dynamic hazard veto",
        "scope": f"{args.split.upper()}_DEVELOPMENT",
        "configurations": configurations,
        "summary": {name: {"delta": row["target_delta"], "recovery": row["oracle_recovery_fraction"],
                           "passes_V1": row["passes_V1"]}
                    for name, row in configurations.items()},
        "provenance": {"code_commit": git_commit(), "code_sha256": sha256_file(__file__),
                       "tree_sha256": sha256_file(args.tree), "target_2023_2024_read": False,
                       "prior_b0_evaluation_already_read": True},
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    temporary.replace(output)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True), flush=True)
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True); ap.add_argument("--packed-root", required=True)
    ap.add_argument("--tree", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=["selection", "evaluation", "holdout"], default="selection")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--kinds", default="")
    ap.add_argument("--arms", default=""); ap.add_argument("--seeds", default="")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
