#!/usr/bin/env python3
"""Frozen cross-dataset replication of the counterfactual hazard veto.

The implementation has two physical stages:

``fit-source``
    Reads only 2022 exports.  It estimates the train-only transition prior,
    selects its strength and all operating points on the source selection
    role, fits hazard probes on the disjoint train+evaluation roles, and writes
    an immutable controller artifact.

``evaluate-target``
    Loads that artifact and applies it once to an ``exclude_same_id`` 2023
    export.  No target label can affect a checkpoint, feature, prior, HSC
    threshold, veto threshold, risk point, or success gate.

Historical experiment entry points are imported only for stateless tree and
metric helpers; none of their behavior is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import (
    FEATURE_NAMES,
    _monotone_project,
    _monotone_step,
    aggregate_metrics,
    build_geometry,
    fit_probe,
    predict_probe,
    trajectory_metrics_per_parcel,
)
from .confusion_tree import load_tree_artifact, tree_fingerprint
from .evaluate_nrw_b0 import _oof_metrics, build_nrw_features, posterior_scores, softmax
from .export_catcrops_hazard_logits import sha256_file
from .nrw_epistemic_hazard_veto import EPISTEMIC_FEATURE_NAMES, epistemic_features
from .nrw_hazard_veto import (
    SINGLE_STREAM_FEATURES,
    _candidate_score_thresholds,
    route_hold,
    route_perfect_hold,
    select_reference_theta,
)
from .nrw_matched_risk_baselines import score_frontier, select_family
from .nrw_stateful_veto import MATCHED_RISK_GRID
from .probe_catcrops_cair import CausalRiskProbe
from .strong_baselines_cache import hsc_independent_grid
from .train_catcrops_baseline import MONTH_ENDS

SEEDS = (0, 7, 42)
FIT_ROLES = ("train", "evaluation")
CALIBRATION_ROLE = "selection"
PRIMARY_RISK = "0.06"
LAMBDA_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260730
EARLY_DAY = 180
# ``pack_catcrops.py`` freezes the packed-region encoding as
# 0=baixter, 1=lleida.  This is distinct from the 1/2 region token stored in
# the ancillary context pack, which is not the array exported here.
REGION_NAMES = {0: "baixter", 1: "lleida"}

ENSEMBLES: dict[str, tuple[int, ...]] = {
    "all": (0, 7, 42),
    "seed0": (0,),
    "seed7": (7,),
    "seed42": (42,),
    "loo0": (7, 42),
    "loo7": (0, 42),
    "loo42": (0, 7),
}

SINGLE_STREAM_INDICES = tuple(
    FEATURE_NAMES.index(name) for name in SINGLE_STREAM_FEATURES
)
SINGLE_FEATURE_NAMES = tuple(SINGLE_STREAM_FEATURES) + tuple(
    name for name in EPISTEMIC_FEATURE_NAMES if name.startswith("current_")
)
DUAL_FEATURE_NAMES = tuple(FEATURE_NAMES) + tuple(EPISTEMIC_FEATURE_NAMES)


def _git_commit() -> str:
    frozen = os.environ.get("PTCR_CODE_COMMIT", "").strip()
    if frozen:
        if len(frozen) != 40 or any(ch not in "0123456789abcdef" for ch in frozen.lower()):
            raise ValueError("PTCR_CODE_COMMIT must be a full 40-character Git SHA")
        return frozen.lower()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_export(directory: Path, expected_scope: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    directory = Path(directory)
    if not (directory / "_SUCCESS").is_file():
        raise ValueError(f"incomplete CatCrops export: {directory}")
    metadata_path = directory / "metadata.json"
    cache_path = directory / "prefix_logits.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("scope") != expected_scope:
        raise ValueError(f"expected {expected_scope} export, found {metadata.get('scope')}")
    if sha256_file(cache_path) != metadata.get("cache_sha256"):
        raise ValueError(f"cache hash differs from metadata: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in handle.files}
    return cache, metadata


def load_aligned_exports(
    directories: list[Path], expected_scope: str
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, np.ndarray], list[dict[str, Any]]]:
    caches: dict[int, dict[str, np.ndarray]] = {}
    metadata_rows: list[dict[str, Any]] = []
    reference: dict[str, np.ndarray] | None = None
    keys = (
        "labels", "previous_class", "roles", "regions", "parcel_ids",
        "raw_indices", "raw_labels", "classes", "cutoff_days",
    )
    for directory in directories:
        cache, metadata = _load_export(Path(directory), expected_scope)
        seed = int(metadata["seed"])
        if seed in caches:
            raise ValueError(f"duplicate seed export: {seed}")
        caches[seed] = cache
        metadata_rows.append(metadata)
        if reference is None:
            reference = cache
        else:
            for key in keys:
                if not np.array_equal(reference[key], cache[key]):
                    raise AssertionError(f"seed exports differ on {key}")
    if set(caches) != set(SEEDS):
        raise ValueError(f"expected seed exports {SEEDS}, found {sorted(caches)}")
    assert reference is not None
    return caches, reference, metadata_rows


def role_masks(roles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(roles).astype(str)
    allowed = set(FIT_ROLES) | {CALIBRATION_ROLE}
    unknown = set(values.tolist()) - allowed
    if unknown:
        raise ValueError(f"source artifact contains forbidden/non-source roles: {sorted(unknown)}")
    fit = np.isin(values, FIT_ROLES)
    calibration = values == CALIBRATION_ROLE
    if not fit.any() or not calibration.any() or np.any(fit & calibration):
        raise AssertionError("fit and calibration roles must be non-empty and disjoint")
    return fit, calibration


def train_transition_prior(
    previous_class: np.ndarray,
    labels: np.ndarray,
    roles: np.ndarray,
    classes: int,
) -> np.ndarray:
    """Estimate T(previous,current) from known-previous 2022 train rows only."""

    previous = np.asarray(previous_class, dtype=np.int64)
    target = np.asarray(labels, dtype=np.int64)
    role = np.asarray(roles).astype(str)
    valid = (role == "train") & (previous > 0)
    if np.any((previous[valid] - 1 < 0) | (previous[valid] - 1 >= classes)):
        raise ValueError("known previous class lies outside source vocabulary")
    counts = np.zeros((classes, classes), dtype=np.float64)
    np.add.at(counts, (previous[valid] - 1, target[valid]), 1.0)
    alpha = 1.0 / classes
    counts += alpha
    counts /= counts.sum(axis=1, keepdims=True)
    return counts.astype(np.float32)


def history_posterior(
    current: np.ndarray,
    previous_class: np.ndarray,
    transition: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Apply a source-train transition prior; unknown history leaves p unchanged."""

    current = np.asarray(current, dtype=np.float64)
    previous = np.asarray(previous_class, dtype=np.int64)
    if lam == 0:
        return current.astype(np.float32)
    result = current.copy()
    known = previous > 0
    if known.any():
        log_values = np.log(np.clip(current[known], 1e-12, 1.0))
        prior = np.log(np.clip(transition[previous[known] - 1], 1e-12, 1.0))
        log_values += float(lam) * prior[:, None, :]
        log_values -= log_values.max(axis=-1, keepdims=True)
        values = np.exp(log_values)
        result[known] = values / values.sum(axis=-1, keepdims=True)
    return result.astype(np.float32)


def select_history_lambda(
    current: np.ndarray,
    labels: np.ndarray,
    previous_class: np.ndarray,
    calibration: np.ndarray,
    transition: np.ndarray,
) -> dict[str, Any]:
    frontier = []
    for lam in LAMBDA_GRID:
        posterior = history_posterior(
            current[calibration], previous_class[calibration], transition, lam
        )
        nll, brier = posterior_scores(posterior, labels[calibration])
        frontier.append({"lambda": lam, "selection_nll": nll, "selection_brier": brier})
    chosen = min(frontier, key=lambda row: (row["selection_nll"], row["lambda"]))
    no_prior = next(row for row in frontier if row["lambda"] == 0.0)
    return {
        "lambda_star": float(chosen["lambda"]),
        "frontier": frontier,
        "history_independent_value": bool(
            chosen["lambda"] > 0
            and chosen["selection_nll"] < no_prior["selection_nll"] - 1e-12
        ),
    }


def build_epistemic_features(
    current_members: np.ndarray,
    history_members: np.ndarray,
    previous_class: np.ndarray,
) -> np.ndarray:
    previous = np.asarray(previous_class, dtype=np.int64)
    safe_previous = np.maximum(previous - 1, 0)
    features = epistemic_features(current_members, history_members, safe_previous)
    # The last feature is previous-crop posterior std.  Unknown history has no
    # such class and must not silently alias class zero.
    features[previous == 0, :, -1] = 0.0
    return features


def build_controller_features(
    current_members: np.ndarray,
    history_members: np.ndarray,
    previous_class: np.ndarray,
    hierarchy: Any,
    *,
    history_mean: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    current = current_members.mean(axis=0)
    # The deployed history stream is defined by applying the frozen prior to
    # the equal-weight current ensemble.  Per-member history streams exist only
    # to expose disagreement; averaging them is not algebraically equivalent
    # because prior fusion renormalizes each member separately.
    history = (
        history_members.mean(axis=0)
        if history_mean is None else np.asarray(history_mean, dtype=np.float32)
    )
    base = build_nrw_features(history, current, previous_class, hierarchy)
    epistemic = build_epistemic_features(current_members, history_members, previous_class)
    dual = np.concatenate([base, epistemic], axis=-1).astype(np.float32)
    current_epistemic = epistemic[..., :4]
    single = np.concatenate([base[..., SINGLE_STREAM_INDICES], current_epistemic], axis=-1)
    return current, history, single.astype(np.float32), dual


def route_permanent_release(
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    release_mask: np.ndarray,
    geo: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Label-free permanent history-to-current release from shared state."""

    history_nodes = np.asarray(history_independent, dtype=np.int64)
    current_nodes = np.asarray(current_independent, dtype=np.int64)
    mask = np.asarray(release_mask, dtype=bool)
    if history_nodes.shape != current_nodes.shape or history_nodes.shape != mask.shape:
        raise ValueError("permanent-release inputs differ in shape")
    held = np.zeros(len(history_nodes), dtype=np.int64)
    released = np.zeros(len(history_nodes), dtype=bool)
    trajectory = np.empty_like(history_nodes)
    for cutoff in range(history_nodes.shape[1]):
        released |= mask[:, cutoff]
        proposal = np.where(released, current_nodes[:, cutoff], history_nodes[:, cutoff])
        held = _monotone_step(proposal, held, geo)
        trajectory[:, cutoff] = held
    return trajectory, released


def _trajectory_delta(
    trajectory: np.ndarray,
    labels: np.ndarray,
    previous_zero: np.ndarray,
    reference: dict[str, np.ndarray],
    geo: dict[str, np.ndarray],
) -> dict[str, float]:
    candidate = trajectory_metrics_per_parcel(trajectory, labels, geo)
    stable = np.asarray(previous_zero) == np.asarray(labels)
    result = {
        key + "_delta": float(np.mean(candidate[key] - reference[key]))
        for key in ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")
    }
    result["stable_aucst_delta"] = (
        float(np.mean(candidate["aucst"][stable] - reference["aucst"][stable]))
        if stable.any() else 0.0
    )
    result["stable_early_aucst_delta"] = (
        float(np.mean(candidate["early_aucst"][stable] - reference["early_aucst"][stable]))
        if stable.any() else 0.0
    )
    return result


def permanent_release_frontier(
    scores: np.ndarray,
    history_independent: np.ndarray,
    current_independent: np.ndarray,
    labels: np.ndarray,
    previous_zero: np.ndarray,
    reference: dict[str, np.ndarray],
    geo: dict[str, np.ndarray],
) -> list[dict[str, float]]:
    rows = []
    at_risk = np.ones_like(scores, dtype=bool)
    for threshold in _candidate_score_thresholds(scores, at_risk):
        trajectory, released = route_permanent_release(
            history_independent, current_independent, scores >= threshold, geo
        )
        rows.append({
            "threshold": float(threshold),
            "veto_rate": float(released.mean()),
            **_trajectory_delta(
                trajectory, labels, previous_zero, reference, geo
            ),
        })
    return rows


def _fit_saved_probe(
    features: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    prevalence = float(y.mean()) if len(y) else 0.0
    if y.sum() == 0 or y.sum() == len(y):
        score = prevalence
        state = {"kind": "constant", "score": torch.tensor(score, dtype=torch.float32)}
        return state, {"kind": "constant", "fit_prevalence": prevalence}
    model, mean, scale = fit_probe(x, y, device)
    state = {
        "kind": "mlp",
        "features": int(x.shape[1]),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "mean": torch.from_numpy(mean),
        "scale": torch.from_numpy(scale),
    }
    return state, {"kind": "mlp", "fit_prevalence": prevalence}


def _predict_saved_probe(
    state: dict[str, Any], features: np.ndarray, device: torch.device
) -> np.ndarray:
    shape = features.shape[:-1]
    flat = np.asarray(features, dtype=np.float32).reshape(-1, features.shape[-1])
    if state["kind"] == "constant":
        return np.full(shape, float(state["score"]), dtype=np.float32)
    model = CausalRiskProbe(int(state["features"]))
    model.load_state_dict(state["state_dict"])
    model.to(device).eval()
    values = predict_probe(
        model,
        flat,
        np.asarray(state["mean"], dtype=np.float32),
        np.asarray(state["scale"], dtype=np.float32),
        device,
    )
    return values.reshape(shape)


def _source_score_frontiers(
    calibration_scores: dict[str, np.ndarray],
    h_independent: np.ndarray,
    c_independent: np.ndarray,
    labels: np.ndarray,
    previous_zero: np.ndarray,
    reference: dict[str, np.ndarray],
    geo: dict[str, np.ndarray],
) -> dict[str, list[dict[str, float]]]:
    frontiers = {}
    for name, scores in calibration_scores.items():
        if name == "permanent_release":
            frontiers[name] = permanent_release_frontier(
                scores, h_independent, c_independent, labels,
                previous_zero, reference, geo,
            )
        else:
            frontiers[name] = score_frontier(
                scores, h_independent, labels, previous_zero, reference, geo
            )
    return frontiers


def fit_source(
    source_directories: list[Path],
    tree_artifact: Path,
    output: Path,
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite source artifact: {output}")
    caches, reference, metadata_rows = load_aligned_exports(source_directories, "source")
    if any(row.get("target_data_read") is not False for row in metadata_rows):
        raise ValueError("source export does not prove target_data_read=false")
    roles = reference["roles"].astype(str)
    fit, calibration = role_masks(roles)
    labels = reference["labels"].astype(np.int64)
    previous = reference["previous_class"].astype(np.int64)
    classes = tuple(int(value) for value in reference["classes"])
    hierarchy, tree_metadata = load_tree_artifact(tree_artifact)
    if hierarchy.n_classes != len(classes):
        raise ValueError("tree and export class counts differ")
    geo = build_geometry(hierarchy)
    transition = train_transition_prior(previous, labels, roles, len(classes))
    device_t = torch.device(device)
    if device_t.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    all_member_posteriors = {seed: softmax(caches[seed]["logits"]) for seed in SEEDS}
    previous_zero = previous - 1

    controller_state: dict[str, Any] = {
        "schema_version": 1,
        "transition": torch.from_numpy(transition),
        "ensembles": {},
    }
    ensemble_results: dict[str, Any] = {}
    for ensemble_name, member_seeds in ENSEMBLES.items():
        current_members = np.stack([all_member_posteriors[seed] for seed in member_seeds])
        current = current_members.mean(axis=0)
        lambda_result = select_history_lambda(
            current, labels, previous, calibration, transition
        )
        lam = float(lambda_result["lambda_star"])
        history_members = np.stack([
            history_posterior(member, previous, transition, lam)
            for member in current_members
        ])
        history_mean = history_posterior(current, previous, transition, lam)
        current, history, single_features, dual_features = build_controller_features(
            current_members, history_members, previous, hierarchy,
            history_mean=history_mean,
        )
        theta_result = select_reference_theta(
            history[calibration], labels[calibration], hierarchy, geo
        )
        anchor_theta = float(theta_result["chosen"]["theta"])
        all_h = hsc_independent_grid(hierarchy, history, np.asarray([anchor_theta]))[0]
        all_c = hsc_independent_grid(hierarchy, current, np.asarray([anchor_theta]))[0]
        _, fit_targets = route_perfect_hold(all_h[fit], labels[fit], geo)
        _, calibration_targets = route_perfect_hold(
            all_h[calibration], labels[calibration], geo
        )
        saved_models: dict[str, Any] = {}
        model_summaries: dict[str, Any] = {}
        calibration_scores: dict[str, np.ndarray] = {}
        learned_feature_sets = [("learned_dual", dual_features)]
        if ensemble_name == "all":
            learned_feature_sets.insert(0, ("learned_single", single_features))
        for name, features in learned_feature_sets:
            state, summary = _fit_saved_probe(
                features[fit].reshape(-1, features.shape[-1]),
                fit_targets.reshape(-1),
                device_t,
            )
            scores = _predict_saved_probe(state, features[calibration], device_t)
            saved_models[name] = state
            model_summaries[name] = {
                **summary,
                "calibration_metrics": _oof_metrics(
                    calibration_targets,
                    np.ones_like(calibration_targets, dtype=bool),
                    scores,
                ),
            }
            calibration_scores[name] = scores
        if ensemble_name == "all":
            calibration_scores.update({
                "confidence_veto": 1.0 - dual_features[
                    calibration, :, FEATURE_NAMES.index("h_top1_mass")
                ],
                "entropy_veto": dual_features[
                    calibration, :, FEATURE_NAMES.index("h_entropy")
                ],
                "conflict_veto": dual_features[
                    calibration, :, FEATURE_NAMES.index("js_divergence_hc")
                ],
                "permanent_release": dual_features[
                    calibration, :, FEATURE_NAMES.index("js_divergence_hc")
                ],
            })
        calibration_reference = trajectory_metrics_per_parcel(
            _monotone_project(all_h[calibration], geo), labels[calibration], geo
        )
        frontiers = _source_score_frontiers(
            calibration_scores,
            all_h[calibration],
            all_c[calibration],
            labels[calibration],
            previous_zero[calibration],
            calibration_reference,
            geo,
        )
        choices = {
            name: select_family(
                theta_result["frontier"], theta_result["chosen"], frontier, name
            )
            for name, frontier in frontiers.items()
        }
        controller_state["ensembles"][ensemble_name] = {
            "member_seeds": torch.tensor(member_seeds, dtype=torch.int64),
            "lambda": torch.tensor(lam, dtype=torch.float32),
            "models": saved_models,
        }
        ensemble_results[ensemble_name] = {
            "member_seeds": list(member_seeds),
            "lambda": lambda_result,
            "anchor_theta": anchor_theta,
            "hsc_frontier": theta_result["frontier"],
            "model_fit": model_summaries,
            "matched_risk_choices": choices,
            "calibration_frontier": frontiers,
        }

    output.mkdir(parents=True, exist_ok=False)
    controller_path = output / "controller.pt"
    torch.save(controller_state, controller_path)
    payload = {
        "schema_version": 1,
        "experiment": "CatCrops source-frozen counterfactual hazard-veto replication",
        "scope": "SOURCE_2022_ONLY_FIT_AND_CALIBRATION",
        "fit_roles": list(FIT_ROLES),
        "calibration_role": CALIBRATION_ROLE,
        "n_fit": int(fit.sum()),
        "n_calibration": int(calibration.sum()),
        "risk_family": list(MATCHED_RISK_GRID),
        "primary_risk": float(PRIMARY_RISK),
        "classes": list(classes),
        "feature_names": {
            "single": list(SINGLE_FEATURE_NAMES),
            "dual": list(DUAL_FEATURE_NAMES),
        },
        "transition_prior": {
            "alpha": 1.0 / len(classes),
            "train_known_previous_rows": int(((roles == "train") & (previous > 0)).sum()),
            "matrix_sha256": hashlib.sha256(transition.tobytes()).hexdigest(),
        },
        "ensembles": ensemble_results,
        "provenance": {
            "target_data_read": False,
            "target_used_for_any_selection": False,
            "source_exports": [
                {
                    "seed": int(row["seed"]),
                    "cache_sha256": row["cache_sha256"],
                    "checkpoint_sha256": row["provenance"]["checkpoint_sha256"],
                }
                for row in sorted(metadata_rows, key=lambda item: int(item["seed"]))
            ],
            "tree_sha256": sha256_file(tree_artifact),
            "tree_fingerprint": tree_fingerprint(hierarchy),
            "tree_metadata": tree_metadata,
            "controller_sha256": sha256_file(controller_path),
            "code_sha256": sha256_file(Path(__file__)),
            "code_commit": _git_commit(),
        },
    }
    _atomic_json(output / "source_frozen.json", payload)
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return payload


def _cluster_aggregate(
    values: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, float]:
    """O(N log N) cluster aggregation; never scan N rows once per cluster."""

    values = np.asarray(values, dtype=np.float64)
    cluster_values = np.asarray(clusters).astype(str)
    unique, inverse = np.unique(cluster_values, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    return sums / counts, float(values.mean())


def _cluster_point(values: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    means, parcel_mean = _cluster_aggregate(values, clusters)
    return {
        "parcel_mean": parcel_mean,
        "equal_cluster_mean": float(means.mean()),
        "n_clusters": len(means),
        "ci_status": "not_computed_secondary_point_estimate",
    }


def _cluster_bootstrap(values: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    means, parcel_mean = _cluster_aggregate(values, clusters)
    if len(means) < 2:
        raise ValueError("paired cluster bootstrap requires at least two clusters")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    # A small row chunk bounds peak RAM for the ~158k-cluster CatCrops target.
    for start in range(0, BOOTSTRAP_REPLICATES, 8):
        stop = min(start + 8, BOOTSTRAP_REPLICATES)
        sample = rng.integers(0, len(means), size=(stop - start, len(means)))
        draws[start:stop] = means[sample].mean(axis=1)
    return {
        "parcel_mean": parcel_mean,
        "equal_cluster_mean": float(means.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "n_clusters": len(means),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
    }


def _target_summary(
    baseline_trajectory: np.ndarray,
    method_trajectory: np.ndarray,
    action_mask: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    regions: np.ndarray,
    clusters: np.ndarray,
    geo: dict[str, np.ndarray],
    *,
    bootstrap: bool,
) -> dict[str, Any]:
    baseline = trajectory_metrics_per_parcel(baseline_trajectory, labels, geo)
    method = trajectory_metrics_per_parcel(method_trajectory, labels, geo)
    aucst = method["aucst"] - baseline["aucst"]
    wrong = method["mean_wrong"] - baseline["mean_wrong"]
    strata = {
        "previous_same": previous == labels + 1,
        "previous_differs": (previous > 0) & (previous != labels + 1),
        "previous_unknown": previous == 0,
    }
    region_rows = {}
    for region in np.unique(regions):
        mask = regions == region
        region_rows[REGION_NAMES.get(int(region), f"region_{int(region)}")] = {
            "n": int(mask.sum()),
            "aucst_delta": float(aucst[mask].mean()),
            "wrong_delta": float(wrong[mask].mean()),
        }
    baseline_correct = geo["desc"][baseline_trajectory, labels[:, None]]
    method_correct = geo["desc"][method_trajectory, labels[:, None]]
    baseline_info = baseline_correct * geo["info"][baseline_trajectory]
    method_info = method_correct * geo["info"][method_trajectory]
    return {
        "baseline": aggregate_metrics(baseline),
        "method": aggregate_metrics(method),
        "aucst_delta": float(aucst.mean()),
        "wrong_delta": float(wrong.mean()),
        "early_aucst_delta": float((method["early_aucst"] - baseline["early_aucst"]).mean()),
        "early_wrong_delta": float((method["early_wrong"] - baseline["early_wrong"]).mean()),
        "action_rate": float(np.asarray(action_mask, dtype=bool).mean()),
        "aucst_cluster_bootstrap": (
            _cluster_bootstrap(aucst, clusters)
            if bootstrap else _cluster_point(aucst, clusters)
        ),
        "strata": {
            name: {
                "n": int(mask.sum()),
                "aucst_delta": float(aucst[mask].mean()),
                "wrong_delta": float(wrong[mask].mean()),
            }
            for name, mask in strata.items() if mask.any()
        },
        "regions": region_rows,
        "per_cutoff": [
            {
                "cutoff_day": int(MONTH_ENDS[cutoff]),
                "information_delta": float(
                    method_info[:, cutoff].mean() - baseline_info[:, cutoff].mean()
                ),
                "wrong_delta": float(
                    (1.0 - method_correct[:, cutoff]).mean()
                    - (1.0 - baseline_correct[:, cutoff]).mean()
                ),
            }
            for cutoff in range(method_trajectory.shape[1])
        ],
    }


def _evaluate_choice(
    choice: dict[str, Any],
    method_name: str,
    scores: np.ndarray,
    history: np.ndarray,
    current: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    regions: np.ndarray,
    clusters: np.ndarray,
    hierarchy: Any,
    geo: dict[str, np.ndarray],
    *,
    bootstrap: bool,
) -> dict[str, Any]:
    baseline_independent = hsc_independent_grid(
        hierarchy, history, np.asarray([float(choice["baseline_theta"])])
    )[0]
    baseline_trajectory = _monotone_project(baseline_independent, geo)
    if choice["source"] == "vanilla_hsc":
        method_trajectory = baseline_trajectory
        action = np.zeros_like(baseline_trajectory, dtype=bool)
    else:
        anchor_h = hsc_independent_grid(
            hierarchy, history, np.asarray([float(choice["anchor_theta"])])
        )[0]
        action = scores >= float(choice["veto_threshold"])
        if method_name == "permanent_release":
            anchor_c = hsc_independent_grid(
                hierarchy, current, np.asarray([float(choice["anchor_theta"])])
            )[0]
            method_trajectory, released = route_permanent_release(
                anchor_h, anchor_c, action, geo
            )
            action = np.broadcast_to(released[:, None], action.shape)
        else:
            method_trajectory = route_hold(anchor_h, action, geo)
    return {
        **choice,
        **_target_summary(
            baseline_trajectory, method_trajectory, action, labels, previous,
            regions, clusters, geo, bootstrap=bootstrap,
        ),
    }


def _evaluate_oracle(
    hsc_choice: dict[str, Any],
    history: np.ndarray,
    labels: np.ndarray,
    previous: np.ndarray,
    regions: np.ndarray,
    clusters: np.ndarray,
    hierarchy: Any,
    geo: dict[str, np.ndarray],
    *,
    bootstrap: bool,
) -> dict[str, Any]:
    independent = hsc_independent_grid(
        hierarchy, history, np.asarray([float(hsc_choice["baseline_theta"])])
    )[0]
    baseline = _monotone_project(independent, geo)
    method, action = route_perfect_hold(independent, labels, geo)
    return _target_summary(
        baseline, method, action, labels, previous, regions, clusters, geo,
        bootstrap=bootstrap,
    )


def _replication_gate(
    primary: dict[str, Any],
    oracle: dict[str, Any],
    sensitivities: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    same = primary["strata"].get("previous_same", {"aucst_delta": float("-inf")})
    differs = primary["strata"].get("previous_differs", {"aucst_delta": float("-inf")})
    checks = {
        "oracle_aucst_at_least_0.01": oracle["aucst_delta"] >= 0.01,
        "dual_aucst_at_least_0.005": primary["aucst_delta"] >= 0.005,
        "paired_ci_lower_above_zero": (
            primary["aucst_cluster_bootstrap"]["ci95_low"] > 0.0
        ),
        "wrong_delta_at_most_0.002": primary["wrong_delta"] <= 0.002,
        "previous_differs_improves": differs["aucst_delta"] > 0.0,
        "previous_same_guardrail": same["aucst_delta"] >= -0.005,
        "all_single_and_loo_directions_positive": all(
            row["aucst_delta"] > 0.0 for row in sensitivities.values()
        ),
    }
    return {
        "checks": {key: bool(value) for key, value in checks.items()},
        "paper_positive_replication": bool(all(checks.values())),
        "failure_policy": "retain_as_boundary_without_target_specific_tuning",
    }


def evaluate_target(
    target_directories: list[Path],
    source_artifact: Path,
    tree_artifact: Path,
    output: Path,
    *,
    device: str = "cuda:0",
    target_mode: str = "exclude_same_id",
) -> dict[str, Any]:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite target evaluation: {output}")
    source_artifact = Path(source_artifact)
    if not (source_artifact / "_SUCCESS").is_file():
        raise ValueError("source controller artifact is incomplete")
    source = json.loads((source_artifact / "source_frozen.json").read_text(encoding="utf-8"))
    controller_path = source_artifact / "controller.pt"
    if sha256_file(controller_path) != source["provenance"]["controller_sha256"]:
        raise ValueError("controller hash differs from frozen source record")
    state = torch.load(controller_path, map_location="cpu", weights_only=True)
    caches, reference, metadata_rows = load_aligned_exports(target_directories, "target")
    if any(row.get("target_mode") != target_mode for row in metadata_rows):
        raise ValueError("target export mode differs from requested evaluation mode")
    if target_mode != "exclude_same_id":
        raise ValueError("primary evaluator is frozen to exclude_same_id; all is a later sensitivity")
    labels = reference["labels"].astype(np.int64)
    previous = reference["previous_class"].astype(np.int64)
    regions = reference["regions"].astype(np.int64)
    parcel_ids = reference["parcel_ids"].astype(np.int64)
    clusters = np.asarray([
        f"{int(region)}:{int(parcel)}" for region, parcel in zip(regions, parcel_ids)
    ])
    if len(np.unique(clusters)) != len(clusters):
        raise AssertionError("exclude_same_id target contains duplicate (region,parcel_id) clusters")
    hierarchy, _ = load_tree_artifact(tree_artifact)
    if source["provenance"]["tree_sha256"] != sha256_file(tree_artifact):
        raise ValueError("target tree differs from source-frozen tree")
    if list(map(int, reference["classes"])) != list(map(int, source["classes"])):
        raise ValueError("target class order differs from source artifact")
    geo = build_geometry(hierarchy)
    device_t = torch.device(device)
    if device_t.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    transition = np.asarray(state["transition"], dtype=np.float32)
    member_posteriors = {seed: softmax(caches[seed]["logits"]) for seed in SEEDS}
    ensemble_results: dict[str, Any] = {}
    for ensemble_name, member_seeds in ENSEMBLES.items():
        frozen = source["ensembles"][ensemble_name]
        if list(member_seeds) != frozen["member_seeds"]:
            raise AssertionError("source member specification changed")
        current_members = np.stack([member_posteriors[seed] for seed in member_seeds])
        lam = float(frozen["lambda"]["lambda_star"])
        history_members = np.stack([
            history_posterior(member, previous, transition, lam)
            for member in current_members
        ])
        history_mean = history_posterior(
            current_members.mean(axis=0), previous, transition, lam
        )
        current, history, single_features, dual_features = build_controller_features(
            current_members, history_members, previous, hierarchy,
            history_mean=history_mean,
        )
        model_states = state["ensembles"][ensemble_name]["models"]
        scores = {
            "learned_dual": _predict_saved_probe(
                model_states["learned_dual"], dual_features, device_t
            ),
        }
        if ensemble_name == "all":
            scores.update({
                "learned_single": _predict_saved_probe(
                    model_states["learned_single"], single_features, device_t
                ),
                "confidence_veto": (
                    1.0 - dual_features[..., FEATURE_NAMES.index("h_top1_mass")]
                ),
                "entropy_veto": dual_features[..., FEATURE_NAMES.index("h_entropy")],
                "conflict_veto": dual_features[
                    ..., FEATURE_NAMES.index("js_divergence_hc")
                ],
                "permanent_release": dual_features[
                    ..., FEATURE_NAMES.index("js_divergence_hc")
                ],
            })
        methods: dict[str, Any] = {}
        for method_name, method_scores in scores.items():
            risk_choices = frozen["matched_risk_choices"][method_name]
            if ensemble_name != "all":
                risk_choices = {PRIMARY_RISK: risk_choices[PRIMARY_RISK]}
            methods[method_name] = {
                risk_key: _evaluate_choice(
                    choice,
                    method_name,
                    method_scores,
                    history,
                    current,
                    labels,
                    previous,
                    regions,
                    clusters,
                    hierarchy,
                    geo,
                    bootstrap=(
                        ensemble_name == "all"
                        and method_name == "learned_dual"
                        and risk_key == PRIMARY_RISK
                    ),
                )
                for risk_key, choice in risk_choices.items()
            }
        oracle_risks = (
            tuple(f"{risk:.2f}" for risk in MATCHED_RISK_GRID)
            if ensemble_name == "all" else (PRIMARY_RISK,)
        )
        oracle = {
            risk_key: _evaluate_oracle(
                frozen["matched_risk_choices"]["learned_dual"][risk_key],
                history, labels, previous, regions, clusters, hierarchy, geo,
                bootstrap=(ensemble_name == "all" and risk_key == PRIMARY_RISK),
            )
            for risk_key in oracle_risks
        }
        ensemble_results[ensemble_name] = {
            "member_seeds": list(member_seeds),
            "lambda": frozen["lambda"],
            "methods": methods,
            "perfect_safe_hold_oracle": oracle,
        }

    primary = ensemble_results["all"]["methods"]["learned_dual"][PRIMARY_RISK]
    oracle = ensemble_results["all"]["perfect_safe_hold_oracle"][PRIMARY_RISK]
    sensitivities = {
        name: ensemble_results[name]["methods"]["learned_dual"][PRIMARY_RISK]
        for name in ENSEMBLES if name != "all"
    }
    gate = _replication_gate(primary, oracle, sensitivities)
    payload = {
        "schema_version": 1,
        "experiment": "CatCrops frozen counterfactual hazard-veto cross-dataset replication",
        "scope": "RETROSPECTIVE_2023_EXCLUDE_SAME_ID",
        "n_target": len(labels),
        "n_clusters": len(np.unique(clusters)),
        "primary_risk": float(PRIMARY_RISK),
        "primary_result": primary,
        "primary_oracle": oracle,
        "sensitivity_primary_results": sensitivities,
        "gate": gate,
        "ensembles": ensemble_results,
        "provenance": {
            "target_data_read": True,
            "target_role": "retrospective_cross_dataset_replication",
            "target_used_for_training": False,
            "target_used_for_checkpoint_selection": False,
            "target_used_for_prior_or_lambda_selection": False,
            "target_used_for_hsc_or_veto_threshold_selection": False,
            "target_used_for_feature_or_success_gate_selection": False,
            "target_mode": target_mode,
            "source_frozen_sha256": sha256_file(source_artifact / "source_frozen.json"),
            "controller_sha256": sha256_file(controller_path),
            "target_exports": [
                {
                    "seed": int(row["seed"]),
                    "cache_sha256": row["cache_sha256"],
                    "checkpoint_sha256": row["provenance"]["checkpoint_sha256"],
                }
                for row in sorted(metadata_rows, key=lambda item: int(item["seed"]))
            ],
            "tree_sha256": sha256_file(tree_artifact),
            "code_sha256": sha256_file(Path(__file__)),
            "code_commit": _git_commit(),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    _atomic_json(output / "target_result.json", payload)
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit-source")
    fit.add_argument("--source-export", action="append", type=Path, required=True)
    fit.add_argument("--tree-artifact", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--device", default="cuda:0")
    target = sub.add_parser("evaluate-target")
    target.add_argument("--target-export", action="append", type=Path, required=True)
    target.add_argument("--source-artifact", type=Path, required=True)
    target.add_argument("--tree-artifact", type=Path, required=True)
    target.add_argument("--output", type=Path, required=True)
    target.add_argument("--target-mode", choices=("exclude_same_id",),
                        default="exclude_same_id")
    target.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    args = parser().parse_args()
    if args.command == "fit-source":
        result = fit_source(
            args.source_export, args.tree_artifact, args.output, device=args.device
        )
        print(json.dumps({
            "status": "source_frozen",
            "output": str(args.output),
            "target_data_read": result["provenance"]["target_data_read"],
        }, indent=2), flush=True)
    else:
        result = evaluate_target(
            args.target_export,
            args.source_artifact,
            args.tree_artifact,
            args.output,
            device=args.device,
            target_mode=args.target_mode,
        )
        print(json.dumps({
            "status": "target_complete",
            "gate": result["gate"],
            "primary_result": result["primary_result"],
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
