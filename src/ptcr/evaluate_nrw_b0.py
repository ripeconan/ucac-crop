#!/usr/bin/env python3
"""Frozen Direction-B NRW B0 actionability evaluation.

The compact GRU produces a current-season posterior.  This module derives the
history posterior from that *same* posterior and a train-only transition matrix,
selects lambda on the spatial selection split, fits the frozen block-OOF release
probe, and reads the evaluation split once for the final B0 verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import (
    EARLY_HORIZON,
    FEATURE_NAMES,
    FULL_HORIZON,
    G1_ORACLE_AUCST,
    G1_ORACLE_WRONG,
    G2_PROBE_AUCST,
    G2_RECOVERY_FRACTION,
    G3_FALSE_RELEASE,
    G3_STABLE_AUCST,
    G5_EARLY_GAIN_FRACTION,
    N_CUTOFFS,
    RELEASE_GRID,
    _average_precision,
    _rows_where,
    build_features,
    build_geometry,
    compute_actionable,
    evaluate_split,
    fit_probe,
    predict_probe,
    previous_same_mask,
    select_release_threshold,
    select_theta_oracle,
)
from .confusion_tree import FlatLabelTree, tree_fingerprint
from .nrw_b0_utils import git_commit, sha256_file
from .probe_catcrops_cair import binary_auc
from .strong_baselines_cache import hsc_independent_grid

LAMBDA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
SEEDS = (0, 7, 42)
ARMS = ("s2", "s2s1")
KINDS = ("full", "core")
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260729


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values -= values.max(axis=-1, keepdims=True)
    values = np.exp(values)
    values /= values.sum(axis=-1, keepdims=True)
    return values.astype(np.float32)


def train_transition_matrix(
    previous: np.ndarray,
    labels: np.ndarray,
    roles: np.ndarray,
    classes: int,
) -> np.ndarray:
    """Train-only adjacent-year T with frozen Dirichlet alpha=1/C."""

    previous = np.asarray(previous, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    roles = np.asarray(roles)
    mask = roles == "train"
    counts = np.zeros((classes, classes), dtype=np.float64)
    np.add.at(counts, (previous[mask], labels[mask]), 1.0)
    alpha = 1.0 / classes
    transition = counts + alpha
    transition /= transition.sum(axis=1, keepdims=True)
    return transition


def history_posterior(
    current: np.ndarray,
    previous: np.ndarray,
    transition: np.ndarray,
    lam: float,
) -> np.ndarray:
    """p_history proportional to p_current * T(previous,current)^lambda."""

    current = np.asarray(current, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.int64)
    if lam == 0:
        return current.astype(np.float32)
    log_post = np.log(np.clip(current, 1e-12, 1.0))
    log_prior = np.log(np.clip(transition[previous], 1e-12, 1.0))
    log_post += float(lam) * log_prior[:, None, :]
    log_post -= log_post.max(axis=-1, keepdims=True)
    posterior = np.exp(log_post)
    posterior /= posterior.sum(axis=-1, keepdims=True)
    return posterior.astype(np.float32)


def posterior_scores(posterior: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=np.int64)
    rows = np.arange(len(labels))[:, None]
    times = np.arange(posterior.shape[1])[None, :]
    truth = posterior[rows, times, labels[:, None]]
    nll = float(-np.log(np.clip(truth, 1e-12, 1.0)).mean())
    onehot = np.eye(posterior.shape[-1], dtype=np.float32)[labels]
    brier = float(np.square(posterior - onehot[:, None, :]).sum(axis=-1).mean())
    return nll, brier


def select_history_lambda(
    current: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    roles: np.ndarray,
    transition: np.ndarray,
) -> dict[str, Any]:
    selection = np.asarray(roles) == "selection"
    frontier = []
    for lam in LAMBDA_GRID:
        posterior = history_posterior(current[selection], previous[selection], transition, lam)
        nll, brier = posterior_scores(posterior, labels[selection])
        frontier.append({"lambda": lam, "selection_nll": nll, "selection_brier": brier})
    chosen = min(frontier, key=lambda row: (row["selection_nll"], row["lambda"]))
    base = next(row for row in frontier if row["lambda"] == 0.0)
    independent = bool(
        chosen["lambda"] > 0
        and chosen["selection_nll"] < base["selection_nll"] - 1e-12
    )
    return {"lambda_star": chosen["lambda"], "frontier": frontier,
            "history_independent_value": independent}


def build_official_hierarchy(tokens: list[str], official_tree: dict[str, Any]) -> FlatLabelTree:
    """ROOT -> official LWK group -> frozen class-map token."""

    code_to_group = {int(row["code"]): row["group"] for row in official_tree["leaves"]}
    token_groups = []
    for token in tokens:
        if token.startswith("CODE_"):
            code = int(token.removeprefix("CODE_"))
            if code not in code_to_group:
                raise KeyError(f"class token has no official group: {token}")
            token_groups.append(code_to_group[code])
        elif token.startswith("OTHER_"):
            token_groups.append(token.removeprefix("OTHER_"))
        else:
            raise ValueError(f"unknown class-map token: {token}")
    groups = sorted(set(token_groups))
    n_classes = len(tokens)
    n_nodes = 1 + len(groups) + n_classes
    group_node = {group: 1 + index for index, group in enumerate(groups)}
    leaf_indices = np.arange(1 + len(groups), n_nodes, dtype=np.int32)
    parent = np.full(n_nodes, -1, dtype=np.int32)
    parent[1:1 + len(groups)] = 0
    for class_index, group in enumerate(token_groups):
        parent[int(leaf_indices[class_index])] = group_node[group]
    descendants = np.zeros((n_nodes, n_classes), dtype=bool)
    descendants[0, :] = True
    for class_index, (leaf, group) in enumerate(zip(leaf_indices, token_groups)):
        descendants[int(leaf), class_index] = True
        descendants[group_node[group], class_index] = True
    counts = descendants.sum(axis=1).astype(np.float64)
    information = np.zeros(n_nodes, dtype=np.float32)
    nonempty = counts > 0
    information[nonempty] = 1.0 - np.log2(counts[nonempty]) / np.log2(n_classes)
    information[0] = 0.0
    information[leaf_indices] = 1.0
    children = [[] for _ in range(n_nodes)]
    for node in range(1, n_nodes):
        children[int(parent[node])].append(node)
    return FlatLabelTree(
        n_classes=n_classes,
        n_nodes=n_nodes,
        parent=parent,
        children=tuple(tuple(row) for row in children),
        descendants=descendants,
        information_coverage=information,
        leaf_indices=leaf_indices,
    )


def block_folds(
    blocks: np.ndarray,
    expected_blocks: int | None = 15,
) -> tuple[np.ndarray, dict[str, int]]:
    """Five sorted round-robin folds; NRW keeps its frozen 15-block default."""

    blocks = np.asarray(blocks).astype(str)
    unique = sorted(set(blocks.tolist()))
    if expected_blocks is not None and len(unique) != expected_blocks:
        raise AssertionError(f"Expected {expected_blocks} selection blocks, got {len(unique)}")
    if len(unique) < 5:
        raise AssertionError(f"At least five selection blocks are required, got {len(unique)}")
    mapping = {block: index % 5 for index, block in enumerate(unique)}
    folds = np.asarray([mapping[block] for block in blocks], dtype=np.int64)
    counts = np.bincount([mapping[block] for block in unique], minlength=5)
    if int(counts.max() - counts.min()) > 1:
        raise AssertionError(f"Block folds are imbalanced: {counts.tolist()}")
    return folds, mapping


def build_nrw_features(
    history: np.ndarray,
    current: np.ndarray,
    previous_class: np.ndarray,
    hierarchy: FlatLabelTree,
) -> np.ndarray:
    """Frozen dual-stream features with a correctly indexed leaf erosion term.

    The generic N0 helper historically indexed node mass with a class index.  NRW
    uses the explicit ``leaf_indices`` mapping so a class argmax is never mistaken
    for an internal-node id; historical N0 artifacts are left unchanged.
    """

    features = build_features(history, current, previous_class, hierarchy)
    h = np.asarray(history, dtype=np.float64)
    mass = h @ np.asarray(hierarchy.descendants, dtype=np.float64).T
    selected_leaf = np.asarray(hierarchy.leaf_indices)[h.argmax(axis=2)]
    selected_mass = np.take_along_axis(mass, selected_leaf[:, :, None], axis=2).squeeze(-1)
    erosion = np.zeros(selected_mass.shape, dtype=np.float64)
    erosion[:, 1:] = np.maximum(0.0, selected_mass[:, :-1] - selected_mass[:, 1:])
    erosion = np.cumsum(erosion, axis=1)
    features[..., FEATURE_NAMES.index("h_branch_mass_erosion")] = erosion.astype(np.float32)
    return features


def _oof_metrics(actionable: np.ndarray, at_risk: np.ndarray,
                 scores: np.ndarray) -> dict[str, float]:
    labels = actionable[at_risk].astype(np.int64)
    values = scores[at_risk].astype(np.float64)
    prevalence = float(labels.mean()) if len(labels) else 0.0
    if labels.sum() == 0 or labels.sum() == len(labels):
        return {"auc": 0.0, "auprc": 0.0, "prevalence": prevalence}
    return {"auc": binary_auc(labels, values),
            "auprc": _average_precision(labels, values),
            "prevalence": prevalence}


def _block_bootstrap(
    values: np.ndarray,
    blocks: np.ndarray,
    expected_blocks: int | None = 15,
) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(blocks).astype(str)
    unique = sorted(set(blocks.tolist()))
    if expected_blocks is not None and len(unique) != expected_blocks:
        raise AssertionError(
            f"Expected {expected_blocks} evaluation blocks, got {len(unique)}"
        )
    means = np.asarray([values[blocks == block].mean() for block in unique])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = means[rng.integers(0, len(means), size=(N_BOOTSTRAP, len(means)))].mean(axis=1)
    return {"parcel_mean": float(values.mean()), "equal_block_mean": float(means.mean()),
            "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975)), "n_blocks": len(unique)}


def _deltas(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    per = candidate["per_parcel"]
    ref = reference["per_parcel"]
    stable = candidate["previous_same"]
    return {
        "aucst_delta": float((per["aucst"] - ref["aucst"]).mean()),
        "early_aucst_delta": float((per["early_aucst"] - ref["early_aucst"]).mean()),
        "wrong_delta": float((per["mean_wrong"] - ref["mean_wrong"]).mean()),
        "early_wrong_delta": float((per["early_wrong"] - ref["early_wrong"]).mean()),
        "stable_aucst_delta": float((per["aucst"][stable] - ref["aucst"][stable]).mean()),
        "stable_early_aucst_delta": float(
            (per["early_aucst"][stable] - ref["early_aucst"][stable]).mean()),
    }


def _gate(oracle: dict[str, float], probe: dict[str, float], recovery: float,
          early_fraction: float, stable_false_release: float,
          release_threshold: float) -> dict[str, bool]:
    g1 = oracle["aucst_delta"] >= G1_ORACLE_AUCST and oracle["wrong_delta"] <= G1_ORACLE_WRONG
    g2 = (release_threshold > 0 and recovery >= G2_RECOVERY_FRACTION
          and probe["aucst_delta"] >= G2_PROBE_AUCST)
    g3 = (oracle["stable_aucst_delta"] >= G3_STABLE_AUCST
          and oracle["wrong_delta"] <= G1_ORACLE_WRONG
          and stable_false_release <= G3_FALSE_RELEASE)
    g5 = (oracle["early_aucst_delta"] > 0
          and oracle["early_wrong_delta"] <= G1_ORACLE_WRONG
          and oracle["stable_early_aucst_delta"] >= G3_STABLE_AUCST
          and early_fraction >= G5_EARLY_GAIN_FRACTION)
    return {"G1_oracle": bool(g1), "G2_learnability": bool(g2),
            "G3_safety": bool(g3), "G5_timing": bool(g5),
            "pass_G1_G2_G3_G5": bool(g1 and g2 and g3 and g5)}


@dataclass
class ConfigArrays:
    result: dict[str, Any]
    probe_gain: np.ndarray
    evaluation_blocks: np.ndarray
    evaluation_keys: np.ndarray


def evaluate_config(
    logits_path: Path,
    packed_meta: dict[str, Any],
    hierarchy: FlatLabelTree,
    device: torch.device,
    kind: str,
    arm: str,
    seed: int,
    expected_selection_blocks: int | None = 15,
    expected_evaluation_blocks: int | None = 15,
) -> ConfigArrays:
    with np.load(logits_path, allow_pickle=False) as cache:
        logits = np.asarray(cache["logits"], dtype=np.float32)
        labels = np.asarray(cache["labels"], dtype=np.int64)
        previous = np.asarray(cache["previous_labels"], dtype=np.int64)
        roles = np.asarray(cache["roles"]).astype(str)
        blocks = np.asarray(cache["blocks"]).astype(str)
        parcel_ids = np.asarray(cache["parcel_ids"], dtype=np.int64)
        years = np.asarray(cache["years"], dtype=np.int64)
    if logits.shape[1:] != (N_CUTOFFS, hierarchy.n_classes):
        raise AssertionError(f"Bad logits shape in {logits_path}: {logits.shape}")
    current = softmax(logits)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lambda_result = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(
        current, previous, transition, float(lambda_result["lambda_star"]))
    geo = build_geometry(hierarchy)
    selection = roles == "selection"
    evaluation = roles == "evaluation"

    theta_result = select_theta_oracle(
        history[selection], current[selection], labels[selection], hierarchy, geo)
    theta = float(theta_result["theta_oracle"])
    sel_h = hsc_independent_grid(hierarchy, history[selection], np.asarray([theta]))[0]
    sel_c = hsc_independent_grid(hierarchy, current[selection], np.asarray([theta]))[0]
    sel_labels = labels[selection]
    sel_previous = previous[selection] + 1  # actionability encoding: zero=unknown
    sel_blocks = blocks[selection]
    signals = compute_actionable(sel_h, sel_c, sel_labels, geo)
    features = build_nrw_features(
        history[selection], current[selection], sel_previous, hierarchy)
    folds, fold_mapping = block_folds(sel_blocks, expected_selection_blocks)
    oof = np.zeros((len(sel_labels), N_CUTOFFS), dtype=np.float32)
    for fold in range(5):
        train_samples = folds != fold
        valid_samples = folds == fold
        train_rows = _rows_where(signals["at_risk_before"], train_samples)
        train_targets = signals["actionable"][train_rows].astype(np.float32)
        if train_targets.sum() == 0:
            continue
        model, mean, scale = fit_probe(features[train_rows], train_targets, device)
        valid_rows = _rows_where(np.ones_like(signals["at_risk_before"]), valid_samples)
        oof[valid_rows] = predict_probe(model, features[valid_rows], mean, scale, device)

    reference_sel = evaluate_split(
        sel_h, sel_c, sel_labels, sel_previous,
        np.zeros_like(signals["actionable"]), geo)
    threshold_metrics: dict[float, dict[str, float]] = {}
    for threshold in RELEASE_GRID:
        release = np.zeros_like(oof, dtype=bool) if threshold == 0 else oof >= threshold
        routed = evaluate_split(sel_h, sel_c, sel_labels, sel_previous, release, geo)
        stable = routed["previous_same"]
        threshold_metrics[float(threshold)] = {
            "aucst_delta": float((routed["per_parcel"]["aucst"]
                                  - reference_sel["per_parcel"]["aucst"]).mean()),
            "wrong_delta": float((routed["per_parcel"]["mean_wrong"]
                                  - reference_sel["per_parcel"]["mean_wrong"]).mean()),
            "stable_aucst_delta": float(
                (routed["per_parcel"]["aucst"][stable]
                 - reference_sel["per_parcel"]["aucst"][stable]).mean()),
        }
    release_threshold, release_reason = select_release_threshold(threshold_metrics)

    all_train_rows = _rows_where(
        signals["at_risk_before"], np.ones(len(sel_labels), dtype=bool))
    all_targets = signals["actionable"][all_train_rows].astype(np.float32)
    eval_scores = np.zeros((int(evaluation.sum()), N_CUTOFFS), dtype=np.float32)
    if all_targets.sum() > 0:
        model, mean, scale = fit_probe(features[all_train_rows], all_targets, device)
        eval_features = build_nrw_features(
            history[evaluation], current[evaluation], previous[evaluation] + 1, hierarchy)
        eval_scores = predict_probe(
            model, eval_features.reshape(-1, len(FEATURE_NAMES)), mean, scale, device
        ).reshape(-1, N_CUTOFFS)

    # Evaluation is first consumed here, after all selection-only choices are frozen.
    eval_h = hsc_independent_grid(hierarchy, history[evaluation], np.asarray([theta]))[0]
    eval_c = hsc_independent_grid(hierarchy, current[evaluation], np.asarray([theta]))[0]
    eval_labels = labels[evaluation]
    eval_previous = previous[evaluation] + 1
    eval_signals = compute_actionable(eval_h, eval_c, eval_labels, geo)
    reference = evaluate_split(
        eval_h, eval_c, eval_labels, eval_previous,
        np.zeros_like(eval_signals["actionable"]), geo)
    oracle = evaluate_split(
        eval_h, eval_c, eval_labels, eval_previous, eval_signals["actionable"], geo)
    probe_mask = (np.zeros_like(eval_scores, dtype=bool) if release_threshold == 0
                  else eval_scores >= release_threshold)
    probe = evaluate_split(eval_h, eval_c, eval_labels, eval_previous, probe_mask, geo)
    oracle_delta = _deltas(oracle, reference)
    probe_delta = _deltas(probe, reference)
    recovery = (probe_delta["aucst_delta"] / oracle_delta["aucst_delta"]
                if abs(oracle_delta["aucst_delta"]) > 1e-12 else 0.0)
    early_fraction = (
        EARLY_HORIZON * probe_delta["early_aucst_delta"]
        / (FULL_HORIZON * oracle_delta["aucst_delta"])
        if abs(oracle_delta["aucst_delta"]) > 1e-12 else 0.0)
    stable = previous_same_mask(eval_previous, eval_labels)
    stable_false_release = float(probe["released"][stable].mean())
    gain = probe["per_parcel"]["aucst"] - reference["per_parcel"]["aucst"]
    transition_sha256 = hashlib.sha256(transition.astype(np.float64).tobytes()).hexdigest()
    evaluation_keys = np.stack(
        [parcel_ids[evaluation], years[evaluation], labels[evaluation]], axis=1)
    evaluation_keys_sha256 = hashlib.sha256(evaluation_keys.tobytes()).hexdigest()
    result = {
        "kind": kind, "arm": arm, "seed": seed,
        "lambda": lambda_result,
        "transition_alpha": 1.0 / hierarchy.n_classes,
        "theta_oracle": theta,
        "release_threshold": float(release_threshold),
        "release_reason": release_reason,
        "oof": _oof_metrics(signals["actionable"], signals["at_risk_before"], oof),
        "selection_block_folds": fold_mapping,
        "reference_aggregate": reference["aggregate"],
        "oracle_aggregate": oracle["aggregate"],
        "probe_aggregate": probe["aggregate"],
        "oracle_deltas": oracle_delta,
        "probe_deltas": probe_delta,
        "oracle_recovery_fraction": float(recovery),
        "early_gain_fraction": float(early_fraction),
        "stable_false_release_rate": stable_false_release,
        "release_event_rate": float(probe["released"].mean()),
        "gate": _gate(oracle_delta, probe_delta, recovery, early_fraction,
                      stable_false_release, release_threshold),
        "probe_gain_block_bootstrap": _block_bootstrap(
            gain, blocks[evaluation], expected_evaluation_blocks
        ),
        "n_selection": int(selection.sum()), "n_evaluation": int(evaluation.sum()),
        "evaluation_unique_parcel_years": len(
            set(zip(parcel_ids[evaluation].tolist(), years[evaluation].tolist()))
        ),
        "provenance": {
            "logits": str(logits_path), "logits_sha256": sha256_file(logits_path),
            "packed_sha256": packed_meta["packed_sha256"],
            "tree_fingerprint": tree_fingerprint(hierarchy),
            "transition_sha256": transition_sha256,
            "evaluation_keys_sha256": evaluation_keys_sha256,
            "target_2023_2024_read": False,
        },
    }
    return ConfigArrays(result=result, probe_gain=gain,
                        evaluation_blocks=blocks[evaluation],
                        evaluation_keys=evaluation_keys)


def paired_increment_summary(configs: dict[tuple[str, str, int], ConfigArrays],
                             kind: str) -> dict[str, Any]:
    seed_rows = []
    stacked = []
    blocks = None
    for seed in SEEDS:
        s2 = configs[(kind, "s2", seed)]
        s1 = configs[(kind, "s2s1", seed)]
        if (not np.array_equal(s2.evaluation_blocks, s1.evaluation_blocks)
                or not np.array_equal(s2.evaluation_keys, s1.evaluation_keys)):
            raise AssertionError(f"Evaluation samples differ between arms: {kind}/seed{seed}")
        increment = s1.probe_gain - s2.probe_gain
        stacked.append(increment)
        blocks = s1.evaluation_blocks
        seed_rows.append({"seed": seed, "mean_increment": float(increment.mean()),
                          "wrong_increment": float(
                              s1.result["probe_deltas"]["wrong_delta"]
                              - s2.result["probe_deltas"]["wrong_delta"])})
    mean_increment = np.mean(np.stack(stacked), axis=0)
    return {"seeds": seed_rows,
            "positive_3_of_3": all(row["mean_increment"] > 0 for row in seed_rows),
            "safety_not_worse_3_of_3": all(row["wrong_increment"] <= 0 for row in seed_rows),
            "seed_averaged_block_bootstrap": _block_bootstrap(mean_increment, blocks)}


def final_verdict(configs: dict[tuple[str, str, int], ConfigArrays]) -> dict[str, Any]:
    arm_gate = {}
    for kind in KINDS:
        for arm in ARMS:
            rows = [configs[(kind, arm, seed)].result for seed in SEEDS]
            arm_gate[f"{kind}_{arm}"] = {
                "history_independent_value_3_of_3": all(
                    row["lambda"]["history_independent_value"] for row in rows),
                "safe_nonzero_release_3_of_3": all(
                    row["gate"]["pass_G1_G2_G3_G5"] and row["release_threshold"] > 0
                    for row in rows),
                "probe_gain_positive_3_of_3": all(
                    row["probe_deltas"]["aucst_delta"] > 0 for row in rows),
            }
    increments = {kind: paired_increment_summary(configs, kind) for kind in KINDS}
    if not arm_gate["full_s2s1"]["history_independent_value_3_of_3"]:
        verdict = "B0_MOOT_HISTORY_HAS_NO_INDEPENDENT_VALUE"
    elif (arm_gate["full_s2s1"]["safe_nonzero_release_3_of_3"]
          and arm_gate["full_s2"]["safe_nonzero_release_3_of_3"]):
        verdict = "PROMOTE_NOT_S1_SPECIFIC"
    elif (arm_gate["full_s2s1"]["safe_nonzero_release_3_of_3"]
          and not arm_gate["full_s2"]["safe_nonzero_release_3_of_3"]
          and increments["full"]["positive_3_of_3"]
          and increments["full"]["safety_not_worse_3_of_3"]
          and increments["core"]["positive_3_of_3"]):
        verdict = "PROMOTE_TO_P0_2A_S1_SPECIFIC"
    else:
        verdict = "NO_PROMOTION_INCONCLUSIVE_GEOMETRY"
    return {"verdict": verdict, "arm_gates": arm_gate,
            "paired_s1_increment": increments,
            "claim_scope": "B0_NOISY_DEVELOPMENT_ONLY; not confirmatory/N3"}


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    packed_meta = {
        kind: json.loads((Path(args.packed_root) / f"nrw_b0_{kind}.json").read_text())
        for kind in KINDS
    }
    tokens = packed_meta["full"]["class_map"]["tokens"]
    if tokens != packed_meta["core"]["class_map"]["tokens"]:
        raise AssertionError("Full/core class maps differ")
    official = json.loads(Path(args.tree).read_text(encoding="utf-8"))
    hierarchy = build_official_hierarchy(tokens, official)
    configs: dict[tuple[str, str, int], ConfigArrays] = {}
    for kind in KINDS:
        for seed in SEEDS:
            for arm in ARMS:
                path = Path(args.model_root) / f"nrw_b0_{kind}_{arm}_seed{seed}_prefix_logits.npz"
                print(f"evaluating {kind}/{arm}/seed{seed}", flush=True)
                configs[(kind, arm, seed)] = evaluate_config(
                    path, packed_meta[kind], hierarchy, device, kind, arm, seed)
    verdict = final_verdict(configs)
    payload = {
        "schema_version": 1,
        "experiment": "Direction B NRW B0 actionability gate",
        "verdict": verdict,
        "configurations": {
            f"{kind}_{arm}_seed{seed}": configs[(kind, arm, seed)].result
            for kind in KINDS for arm in ARMS for seed in SEEDS
        },
        "provenance": {
            "tree": str(args.tree), "tree_sha256": sha256_file(args.tree),
            "code_commit": args.code_commit or git_commit(),
            "evaluator_code_sha256": sha256_file(__file__),
            "actionability_helper_sha256": sha256_file(
                Path(__file__).with_name("actionability_probe.py")),
            "evaluation_read_once": True,
            "target_2023_2024_read": False,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--packed-root", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--code-commit", default=None,
                    help="Explicit local commit when the remote code copy has no .git directory")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
