#!/usr/bin/env python3
"""Epistemic-aware counterfactual hazard veto from three frozen NRW seeds.

This is one structural extension of the dual-stream hazard model: member
disagreement is exposed to the probe so taxonomy/temporal shift need not be inferred
from the mean posterior alone.  Backbone weights and ensemble weights stay frozen.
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
    build_geometry,
    trajectory_metrics_per_parcel,
)
from .evaluate_nrw_b0 import (
    _oof_metrics,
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
    _fit_full_probe,
    _fit_oof_probe,
    route_perfect_hold,
    select_reference_theta,
)
from .nrw_matched_risk_baselines import evaluate_choices, score_frontier, select_family
from .strong_baselines_cache import hsc_independent_grid


EPISTEMIC_FEATURE_NAMES = (
    "current_mutual_information",
    "current_max_class_std",
    "current_argmax_disagreement",
    "current_mean_l1_deviation",
    "history_mutual_information",
    "history_max_class_std",
    "history_argmax_disagreement",
    "history_previous_crop_std",
)


def _entropy(probability: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(values * np.log(values), axis=-1)


def _argmax_disagreement(member_probability: np.ndarray) -> np.ndarray:
    labels = member_probability.argmax(axis=-1)  # M,N,T
    members = labels.shape[0]
    agreement = np.zeros(labels.shape[1:], dtype=np.float64)
    for member in range(members):
        agreement = np.maximum(
            agreement,
            np.mean(labels == labels[member:member + 1], axis=0),
        )
    return 1.0 - agreement


def epistemic_features(
    current_members: np.ndarray,
    history_members: np.ndarray,
    previous: np.ndarray,
) -> np.ndarray:
    """Eight label-free, prefix-local disagreement features."""
    current_mean = current_members.mean(axis=0)
    history_mean = history_members.mean(axis=0)
    previous_probability = np.take_along_axis(
        history_members,
        np.asarray(previous, dtype=np.int64)[None, :, None, None],
        axis=-1,
    ).squeeze(-1)
    current_mi = _entropy(current_mean) - _entropy(current_members).mean(axis=0)
    history_mi = _entropy(history_mean) - _entropy(history_members).mean(axis=0)
    current_l1 = np.abs(current_members - current_mean[None]).sum(axis=-1).mean(axis=0)
    features = np.stack([
        current_mi,
        current_members.std(axis=0).max(axis=-1),
        _argmax_disagreement(current_members),
        current_l1,
        history_mi,
        history_members.std(axis=0).max(axis=-1),
        _argmax_disagreement(history_members),
        previous_probability.std(axis=0),
    ], axis=-1)
    return features.astype(np.float32)


def _load_aligned(paths: list[Path]) -> tuple[list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    caches = []
    for path in paths:
        handle = np.load(path, allow_pickle=False)
        caches.append({key: handle[key] for key in handle.files})
    reference = caches[0]
    for cache in caches[1:]:
        for key in ("labels", "previous_labels", "parcel_ids", "years", "roles", "blocks"):
            if not np.array_equal(reference[key].astype(str), cache[key].astype(str)):
                raise AssertionError(f"seed caches not aligned on {key}")
    return caches, reference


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
        for member in current_members])
    geo = build_geometry(hierarchy)
    selection, target = roles == "selection", roles == split
    theta = select_reference_theta(history[selection], labels[selection], hierarchy, geo)
    anchor_theta = float(theta["chosen"]["theta"])
    all_h = hsc_independent_grid(hierarchy, history, np.asarray([anchor_theta]))[0]
    selection_reference = trajectory_metrics_per_parcel(
        _monotone_project(all_h[selection], geo), labels[selection], geo)
    base = build_nrw_features(history, current, previous + 1, hierarchy)
    epi = epistemic_features(current_members, history_members, previous)
    features = np.concatenate([base, epi], axis=-1)
    _, targets = route_perfect_hold(all_h[selection], labels[selection], geo)
    folds, mapping = block_folds(blocks[selection])
    oof = _fit_oof_probe(
        features[selection], targets, np.ones_like(targets, dtype=bool), folds, device)
    frontier = score_frontier(
        oof, all_h[selection], labels[selection], previous[selection], selection_reference, geo)
    choices = select_family(theta["frontier"], theta["chosen"], frontier, "epistemic_dual")
    if split == "selection":
        scores = oof
    else:
        scores = _fit_full_probe(
            features[selection], targets, np.ones_like(targets, dtype=bool),
            features[target], device)
    return {
        "split": split, "lambda": lam, "anchor_theta": anchor_theta,
        "fold_mapping": mapping,
        "feature_names": list(FEATURE_NAMES + EPISTEMIC_FEATURE_NAMES),
        "oof": _oof_metrics(targets, np.ones_like(targets, dtype=bool), oof),
        "matched_risk_choices": choices,
        "matched_risk_target": evaluate_choices(
            choices, scores, history[target], labels[target], previous[target],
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
        paths = [Path(args.model_root) / f"nrw_b0_{kind}_s2_seed{seed}_prefix_logits.npz"
                 for seed in (0, 7, 42)]
        print(f"epistemic hazard {kind}", flush=True)
        configurations[kind] = run_configuration(paths, hierarchy, args.split, device)
    payload = {
        "schema_version": 1,
        "experiment": "epistemic-aware dual-stream counterfactual hazard veto",
        "scope": f"{args.split.upper()}_POST_TEMPORAL_DEVELOPMENT",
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
    ap.add_argument(
        "--split",
        choices=("selection", "evaluation", "holdout", "external"),
        default="holdout",
    )
    ap.add_argument("--kinds", default="full")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
