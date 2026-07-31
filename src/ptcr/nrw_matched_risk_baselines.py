#!/usr/bin/env python3
"""Matched-risk stateless controls for the NRW state-conditioned veto.

This module deliberately keeps the action (one-cutoff hold) and the complete HSC
frontier identical to :mod:`nrw_stateful_veto`.  It changes only the veto score:
fixed confidence/entropy/conflict scores or a posterior-only learned hazard score.
Consequently it tests whether explicit publisher state is necessary rather than
crediting a different operating point to the proposed policy.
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
    _monotone_project,
    aggregate_metrics,
    build_geometry,
    trajectory_metrics_per_parcel,
)
from .evaluate_nrw_b0 import (
    ARMS,
    KINDS,
    SEEDS,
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
    SINGLE_STREAM_FEATURES,
    _candidate_score_thresholds,
    _fit_full_probe,
    _fit_oof_probe,
    _veto_delta,
    route_hold,
    route_perfect_hold,
    select_reference_theta,
)
from .nrw_stateful_veto import MATCHED_RISK_GRID
from .strong_baselines_cache import hsc_independent_grid


def paired_block_bootstrap(values: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Frozen paired block bootstrap, allowing an untouched region's block count."""
    block_strings = np.asarray(blocks).astype(str)
    unique = sorted(set(block_strings.tolist()))
    if len(unique) == 15:
        return _block_bootstrap(values, blocks)
    if len(unique) < 10:
        raise AssertionError(f"At least 10 target blocks required, got {len(unique)}")
    means = np.asarray([np.asarray(values)[block_strings == block].mean() for block in unique])
    rng = np.random.default_rng(20260730)
    draws = means[rng.integers(0, len(means), size=(2000, len(means)))].mean(axis=1)
    return {
        "parcel_mean": float(np.asarray(values).mean()),
        "equal_block_mean": float(means.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "n_blocks": len(unique),
    }


def score_frontier(
    scores: np.ndarray,
    independent: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    reference: dict[str, np.ndarray],
    geo: dict[str, np.ndarray],
) -> list[dict[str, float]]:
    """Build the complete selection frontier for a label-free stateless score."""

    rows: list[dict[str, float]] = []
    at_risk = np.ones_like(scores, dtype=bool)
    for threshold in _candidate_score_thresholds(scores, at_risk):
        veto = scores >= threshold
        trajectory = route_hold(independent, veto, geo)
        delta, _ = _veto_delta(trajectory, labels, previous, reference, geo)
        rows.append({
            "threshold": float(threshold),
            "veto_rate": float(veto.mean()),
            **delta,
        })
    return rows


def select_family(
    hsc_frontier: list[dict[str, float]],
    anchor: dict[str, float],
    control_frontier: list[dict[str, float]],
    name: str,
) -> dict[str, dict[str, Any]]:
    """Select a control-or-HSC point independently at every frozen risk limit."""

    choices: dict[str, dict[str, Any]] = {}
    for risk in MATCHED_RISK_GRID:
        hsc = [row for row in hsc_frontier if row["mean_wrong"] <= risk + 1e-12]
        if not hsc:
            raise RuntimeError(f"no HSC point satisfies risk={risk}")
        baseline = max(hsc, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]))
        feasible = []
        for row in control_frontier:
            absolute = {
                "threshold": row["threshold"],
                "veto_rate": row["veto_rate"],
                "aucst": anchor["aucst"] + row["aucst_delta"],
                "mean_wrong": anchor["mean_wrong"] + row["mean_wrong_delta"],
                "early_aucst": anchor["early_aucst"] + row["early_aucst_delta"],
                "early_wrong": anchor["early_wrong"] + row["early_wrong_delta"],
            }
            if absolute["mean_wrong"] <= risk + 1e-12:
                feasible.append(absolute)
        best = max(feasible, key=lambda row: (
            row["aucst"], -row["mean_wrong"], row["threshold"])) if feasible else None
        use = best is not None and best["aucst"] > baseline["aucst"] + 1e-12
        method = best if use else baseline
        choices[f"{risk:.2f}"] = {
            "risk_limit": risk,
            "source": name if use else "vanilla_hsc",
            "baseline_theta": baseline["theta"],
            "anchor_theta": anchor["theta"],
            "veto_threshold": best["threshold"] if use else None,
            "selection_baseline": baseline,
            "selection_method": method,
            "selection_aucst_delta": method["aucst"] - baseline["aucst"],
            "selection_wrong_delta": method["mean_wrong"] - baseline["mean_wrong"],
        }
    return choices


def evaluate_choices(
    choices: dict[str, dict[str, Any]],
    scores: np.ndarray,
    history: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    blocks: np.ndarray,
    hierarchy: Any,
    geo: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Apply frozen choices and report paired parcel/block differences."""

    result: dict[str, dict[str, Any]] = {}
    block_strings = blocks.astype(str)
    for risk_key, choice in choices.items():
        baseline_independent = hsc_independent_grid(
            hierarchy, history, np.asarray([float(choice["baseline_theta"])]))[0]
        baseline_trajectory = _monotone_project(baseline_independent, geo)
        baseline_per = trajectory_metrics_per_parcel(baseline_trajectory, labels, geo)
        if choice["source"] == "vanilla_hsc":
            method_trajectory = baseline_trajectory
            veto = np.zeros_like(method_trajectory, dtype=bool)
        else:
            anchor_independent = hsc_independent_grid(
                hierarchy, history, np.asarray([float(choice["anchor_theta"])]))[0]
            veto = scores >= float(choice["veto_threshold"])
            method_trajectory = route_hold(anchor_independent, veto, geo)
        method_per = trajectory_metrics_per_parcel(method_trajectory, labels, geo)
        aucst = method_per["aucst"] - baseline_per["aucst"]
        wrong = method_per["mean_wrong"] - baseline_per["mean_wrong"]
        baseline_correct = geo["desc"][baseline_trajectory, labels[:, None]]
        method_correct = geo["desc"][method_trajectory, labels[:, None]]
        baseline_information = baseline_correct * geo["info"][baseline_trajectory]
        method_information = method_correct * geo["info"][method_trajectory]
        same = np.asarray(previous) == np.asarray(labels)
        result[risk_key] = {
            **choice,
            "target_baseline": aggregate_metrics(baseline_per),
            "target_method": aggregate_metrics(method_per),
            "target_aucst_delta": float(aucst.mean()),
            "target_wrong_delta": float(wrong.mean()),
            "target_veto_rate": float(veto.mean()),
            "target_aucst_block_bootstrap": paired_block_bootstrap(aucst, blocks),
            "target_paired_block_differences": {
                block: {
                    "aucst": float(aucst[block_strings == block].mean()),
                    "mean_wrong": float(wrong[block_strings == block].mean()),
                    "n": int((block_strings == block).sum()),
                }
                for block in sorted(set(block_strings.tolist()))
            },
            "target_strata": {
                name: {
                    "n": int(mask.sum()),
                    "baseline": aggregate_metrics(
                        {key: value[mask] for key, value in baseline_per.items()}),
                    "method": aggregate_metrics(
                        {key: value[mask] for key, value in method_per.items()}),
                    "aucst_delta": float(aucst[mask].mean()),
                    "wrong_delta": float(wrong[mask].mean()),
                }
                for name, mask in (("previous_same", same), ("rotation", ~same))
                if mask.any()
            },
            "target_per_cutoff": [
                {
                    "cutoff_index": cutoff,
                    "information_delta": float(
                        method_information[:, cutoff].mean()
                        - baseline_information[:, cutoff].mean()),
                    "wrong_delta": float(
                        (1.0 - method_correct[:, cutoff]).mean()
                        - (1.0 - baseline_correct[:, cutoff]).mean()),
                }
                for cutoff in range(method_trajectory.shape[1])
            ],
        }
    return result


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
    lam = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(current, previous, transition, lam["lambda_star"])
    geo = build_geometry(hierarchy)
    selection = roles == "selection"
    target = roles == split
    theta = select_reference_theta(history[selection], labels[selection], hierarchy, geo)
    anchor_theta = float(theta["chosen"]["theta"])
    all_h = hsc_independent_grid(hierarchy, history, np.asarray([anchor_theta]))[0]
    selection_reference = trajectory_metrics_per_parcel(
        _monotone_project(all_h[selection], geo), labels[selection], geo)
    features = build_nrw_features(history, current, previous + 1, hierarchy)

    # Complete teacher-forced safe-hold episode; unlike first-harm this includes
    # every unsafe proposal while the publisher remains at the held node.
    _, dynamic_targets = route_perfect_hold(all_h[selection], labels[selection], geo)
    folds, mapping = block_folds(blocks[selection])
    variants: dict[str, dict[str, Any]] = {}
    single = [FEATURE_NAMES.index(name) for name in SINGLE_STREAM_FEATURES]
    learned = {
        "stateless_single": features[..., single],
        "stateless_dual": features,
    }
    for name, all_features in learned.items():
        oof = _fit_oof_probe(
            all_features[selection], dynamic_targets,
            np.ones_like(dynamic_targets, dtype=bool), folds, device)
        frontier = score_frontier(
            oof, all_h[selection], labels[selection], previous[selection],
            selection_reference, geo)
        choices = select_family(theta["frontier"], theta["chosen"], frontier, name)
        if split == "selection":
            scores = oof
        else:
            scores = _fit_full_probe(
                all_features[selection], dynamic_targets,
                np.ones_like(dynamic_targets, dtype=bool), all_features[target], device)
        variants[name] = {
            "matched_risk_choices": choices,
            "matched_risk_target": evaluate_choices(
                choices, scores, history[target], labels[target], previous[target],
                blocks[target], hierarchy, geo),
        }

    simple = {
        "confidence_veto": 1.0 - features[..., FEATURE_NAMES.index("h_top1_mass")],
        "entropy_veto": features[..., FEATURE_NAMES.index("h_entropy")],
        "conflict_veto": features[..., FEATURE_NAMES.index("js_divergence_hc")],
    }
    for name, scores in simple.items():
        frontier = score_frontier(
            scores[selection], all_h[selection], labels[selection], previous[selection],
            selection_reference, geo)
        choices = select_family(theta["frontier"], theta["chosen"], frontier, name)
        variants[name] = {
            "matched_risk_choices": choices,
            "matched_risk_target": evaluate_choices(
                choices, scores[target], history[target], labels[target], previous[target],
                blocks[target], hierarchy, geo),
        }
    return {
        "split": split,
        "lambda": lam,
        "anchor_theta": anchor_theta,
        "fold_mapping": mapping,
        "variants": variants,
        "provenance": {
            "logits": str(logits_path),
            "logits_sha256": sha256_file(logits_path),
            "evaluation_read": split == "evaluation",
        },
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
                print(f"matched controls {name}", flush=True)
                path = Path(args.model_root) / f"nrw_b0_{kind}_{arm}_seed{seed}_prefix_logits.npz"
                configurations[name] = run_configuration(path, hierarchy, args.split, device)
    payload = {
        "schema_version": 1,
        "experiment": "NRW matched-risk state ablations and simple veto controls",
        "scope": f"{args.split.upper()}_DEVELOPMENT",
        "configurations": configurations,
        "provenance": {"code_commit": git_commit(), "risk_grid": MATCHED_RISK_GRID},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--packed-root", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=("selection", "evaluation", "holdout"), default="evaluation")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--arms", default="s2")
    ap.add_argument("--seeds", default="0,7,42")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
