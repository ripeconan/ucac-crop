#!/usr/bin/env python3
"""Retrospective NRW external-v2 audit of the ordered two-head UCAC policy.

The source-refit proposal-hazard model is reconstructed exactly from the
frozen source roles.  Its forced-hold decision precedes the source-fitted,
certificate-constrained branch action head.  Invalid inward-core parcels use
the frozen full-polygon HSC, so their paired difference is exactly zero.

This audit was designed after external-v2 had already been read.  It can test
algorithmic compatibility and falsify a proposed unification, but it is not a
new untouched confirmation experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .action_certificates import apply_certificate, consensus_mask
from .actionability_probe import (
    _monotone_project,
    build_geometry,
    fit_probe,
    predict_probe,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from .branch_local_prior_controller import (
    RiskCalibrator,
    calibrate_finite_scores,
    load_evidence_model,
    rollout_controller,
    score_true_path_states,
)
from .evaluate_composite_ucac import _summarize
from .evaluate_nrw_b0 import (
    build_nrw_features,
    build_official_hierarchy,
    history_posterior,
    select_history_lambda,
    softmax,
    train_transition_matrix,
)
from .export_catcrops_hazard_logits import sha256_file
from .nrw_epistemic_hazard_veto import _load_aligned, epistemic_features
from .nrw_hazard_veto import route_perfect_hold, select_reference_theta
from .rich_action_oracle import CandidateTables, solve_rich_action_oracles
from .strong_baselines_cache import hsc_independent_grid


FIT_ROLES = ("train", "evaluation")
CALIBRATION_ROLE = "selection"
TARGET_ROLE = "external"
PRIMARY_RISK = "0.06"


def _member_paths(root: Path, kind: str) -> list[Path]:
    return [
        root / f"nrw_b0_{kind}_s2_seed{seed}_prefix_logits.npz"
        for seed in (0, 7, 42)
    ]


def _geometry_qualified(
    per: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    core_blocks: np.ndarray,
    full_blocks: np.ndarray,
) -> dict[str, Any]:
    aucst = np.asarray(per["aucst"] - reference["aucst"], dtype=np.float64)
    wrong = np.asarray(
        per["mean_wrong"] - reference["mean_wrong"], dtype=np.float64
    )
    unique_full, full_counts = np.unique(full_blocks.astype(str), return_counts=True)
    full_count = dict(zip(unique_full.tolist(), full_counts.tolist()))
    rows: dict[str, dict[str, float | int]] = {}
    block_aucst = []
    block_wrong = []
    for block in unique_full:
        selected = core_blocks.astype(str) == block
        n_full = int(full_count[str(block)])
        n_core = int(selected.sum())
        aucst_delta = float(aucst[selected].sum() / n_full)
        wrong_delta = float(wrong[selected].sum() / n_full)
        block_aucst.append(aucst_delta)
        block_wrong.append(wrong_delta)
        rows[str(block)] = {
            "n_full": n_full,
            "n_core": n_core,
            "aucst_delta_with_zero_fallback": aucst_delta,
            "wrong_delta_with_zero_fallback": wrong_delta,
        }
    rng = np.random.default_rng(20260731)

    def bootstrap(values: list[float]) -> dict[str, Any]:
        values_np = np.asarray(values, dtype=np.float64)
        draws = values_np[
            rng.integers(0, len(values_np), size=(2000, len(values_np)))
        ].mean(axis=1)
        return {
            "equal_block_mean": float(values_np.mean()),
            "ci95": [
                float(np.quantile(draws, 0.025)),
                float(np.quantile(draws, 0.975)),
            ],
            "n_blocks": int(len(values_np)),
        }

    total_full = int(len(full_blocks))
    total_core = int(len(core_blocks))
    gain = float(aucst.sum() / total_full)
    wrong_gain = float(wrong.sum() / total_full)
    aucst_ci = bootstrap(block_aucst)
    wrong_ci = bootstrap(block_wrong)
    checks = {
        "core_coverage_at_least_0p75": total_core / total_full >= 0.75,
        "full_population_aucst_gain_at_least_0p005": gain >= 0.005,
        "full_population_wrong_delta_at_most_0p002": wrong_gain <= 0.002,
        "paired_block_aucst_ci_lower_positive": aucst_ci["ci95"][0] > 0,
    }
    return {
        "n_full": total_full,
        "n_core": total_core,
        "core_coverage": total_core / total_full,
        "aucst_delta": gain,
        "mean_wrong_delta": wrong_gain,
        "aucst_paired_block_bootstrap": aucst_ci,
        "wrong_paired_block_bootstrap": wrong_ci,
        "block_differences": rows,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite NRW composite result: {output}")
    device = torch.device(args.device)
    packed = json.loads((Path(args.packed_root) / "nrw_b0_full.json").read_text())
    official = json.loads(Path(args.tree).read_text())
    hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
    geo = build_geometry(hierarchy)

    paths = _member_paths(Path(args.model_root), "core")
    caches, arrays = _load_aligned(paths)
    labels = arrays["labels"].astype(np.int64)
    previous = arrays["previous_labels"].astype(np.int64)
    roles = arrays["roles"].astype(str)
    blocks = arrays["blocks"].astype(str)
    current_members = np.stack([softmax(cache["logits"]) for cache in caches])
    current = current_members.mean(axis=0)
    transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
    lam = select_history_lambda(current, labels, previous, roles, transition)
    history = history_posterior(
        current, previous, transition, float(lam["lambda_star"])
    )
    history_members = np.stack(
        [
            history_posterior(
                member, previous, transition, float(lam["lambda_star"])
            )
            for member in current_members
        ]
    )
    fit = np.isin(roles, FIT_ROLES)
    calibration = roles == CALIBRATION_ROLE
    target = roles == TARGET_ROLE
    if not fit.any() or not calibration.any() or not target.any():
        raise AssertionError("missing frozen fit/calibration/external roles")

    theta_result = select_reference_theta(
        history[calibration], labels[calibration], hierarchy, geo
    )
    theta = float(theta_result["chosen"]["theta"])
    independent = hsc_independent_grid(
        hierarchy, history, np.asarray([theta], dtype=np.float64)
    )[0]
    fit_targets = route_perfect_hold(independent[fit], labels[fit], geo)[1]
    base = build_nrw_features(history, current, previous + 1, hierarchy)
    epi = epistemic_features(current_members, history_members, previous)
    features = np.concatenate([base, epi], axis=-1)
    model, mean, scale = fit_probe(
        features[fit].reshape(-1, features.shape[-1]),
        fit_targets.reshape(-1).astype(np.float32),
        device,
    )
    hazard_scores = predict_probe(
        model,
        features[target].reshape(-1, features.shape[-1]),
        mean,
        scale,
        device,
    ).reshape((-1, features.shape[1]))
    hazard_frozen = json.loads(Path(args.hazard_result).read_text())
    hazard_config = hazard_frozen["configurations"]["core"]
    if abs(float(hazard_config["anchor_theta"]) - theta) > 1e-12:
        raise AssertionError("reconstructed NRW theta differs from frozen hazard artifact")
    hazard_choice = hazard_config["matched_risk_choices"][PRIMARY_RISK]
    hazard_threshold = float(hazard_choice["veto_threshold"])
    forced_hold = hazard_scores >= hazard_threshold

    target_history = history[target]
    target_current = current[target]
    target_labels = labels[target]
    solved = solve_rich_action_oracles(
        target_history,
        target_current,
        target_labels,
        hierarchy,
        theta,
        batch_size=4096,
    )
    tables = solved["candidate_tables"]
    assert isinstance(tables, CandidateTables)
    branch_frozen = json.loads(Path(args.branch_controller).read_text())
    if branch_frozen["dataset"] != "nrw_core_s2":
        raise ValueError("branch controller is not the frozen NRW core-S2 adapter")
    evidence = load_evidence_model(
        branch_frozen["provenance"]["model_path"], device
    )
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(
            branch_frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32
        ),
        y_thresholds=np.asarray(
            branch_frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32
        ),
    )
    action_scores, action_values = score_true_path_states(
        evidence,
        target_history,
        target_current,
        tables,
        geo,
        device,
        return_values=True,
    )
    action_scores = calibrate_finite_scores(action_scores, calibrator)
    persistence = int(branch_frozen["action_certificate"]["persistence_cutoffs"])
    allowed = consensus_mask(
        tables,
        geo,
        np.asarray(hierarchy.parent, dtype=np.int64),
        persistence,
    )
    action_scores, action_values = apply_certificate(
        action_scores, action_values, allowed
    )
    thresholds = {
        family: float(branch_frozen["threshold_selection"][family]["chosen"]["threshold"])
        for family in ("defer_only", "global", "branch_local")
    }

    # Matched-risk evaluation compares the anchor policy plus learned control
    # against the best vanilla HSC satisfying the same source risk limit.  The
    # latter can have a stricter theta than the anchor used to generate actions.
    baseline_theta = float(hazard_choice["baseline_theta"])
    baseline_independent = hsc_independent_grid(
        hierarchy,
        target_history,
        np.asarray([baseline_theta], dtype=np.float64),
    )[0]
    reference_trajectory = _monotone_project(baseline_independent, geo)
    reference = trajectory_metrics_per_parcel(
        reference_trajectory, target_labels, geo
    )
    stable = previous_same_mask(previous[target] + 1, target_labels)
    hazard_rollout = rollout_controller(
        action_scores,
        tables,
        target_labels,
        geo,
        -1.0,
        "branch_local",
        base_threshold=1.0,
        decision_rule="risk_value",
        values=action_values,
        forced_hold_mask=forced_hold,
    )
    branch_rollout = rollout_controller(
        action_scores,
        tables,
        target_labels,
        geo,
        thresholds["branch_local"],
        "branch_local",
        base_threshold=thresholds["defer_only"],
        decision_rule="risk_value",
        values=action_values,
    )
    composite_rollout = rollout_controller(
        action_scores,
        tables,
        target_labels,
        geo,
        thresholds["branch_local"],
        "branch_local",
        base_threshold=thresholds["defer_only"],
        decision_rule="risk_value",
        values=action_values,
        forced_hold_mask=forced_hold,
    )
    target_blocks = blocks[target]
    components = {
        "hazard_only": _summarize(
            hazard_rollout["metrics_per_parcel"],
            reference,
            stable,
            target_blocks,
            20260731,
        ),
        "branch_only": _summarize(
            branch_rollout["metrics_per_parcel"],
            reference,
            stable,
            target_blocks,
            20260733,
        ),
        "composite": _summarize(
            composite_rollout["metrics_per_parcel"],
            reference,
            stable,
            target_blocks,
            20260735,
        ),
    }
    frozen_hazard_target = hazard_config["matched_risk_target"][PRIMARY_RISK]
    reproduction_error = {
        "aucst_delta": abs(
            components["hazard_only"]["deltas"]["aucst_delta"]
            - float(frozen_hazard_target["target_aucst_delta"])
        ),
        "mean_wrong_delta": abs(
            components["hazard_only"]["deltas"]["mean_wrong_delta"]
            - float(frozen_hazard_target["target_wrong_delta"])
        ),
    }
    if max(reproduction_error.values()) > 1e-8:
        raise AssertionError(
            f"hazard-only reproduction drifted from external-v2: {reproduction_error}"
        )

    _, full_arrays = _load_aligned(_member_paths(Path(args.model_root), "full"))
    full_target = full_arrays["roles"].astype(str) == TARGET_ROLE
    geometry = {
        name: _geometry_qualified(
            rollout["metrics_per_parcel"],
            reference,
            target_blocks,
            full_arrays["blocks"].astype(str)[full_target],
        )
        for name, rollout in (
            ("hazard_only", hazard_rollout),
            ("branch_only", branch_rollout),
            ("composite", composite_rollout),
        )
    }
    composite = components["composite"]
    checks = {
        "hazard_only_reproduces_external_v2": max(reproduction_error.values()) <= 1e-8,
        "core_composite_aucst_ci_lower_positive": (
            composite["paired_group_bootstrap"]["aucst_delta"]["ci95"][0] > 0
        ),
        "core_composite_wrong_delta_at_most_0p002": (
            composite["deltas"]["mean_wrong_delta"] <= 0.002
        ),
        "geometry_qualified_composite_passes": geometry["composite"]["pass"],
    }
    payload = {
        "schema_version": 1,
        "experiment": "ordered two-head unified counterfactual action controller",
        "dataset": "NRW external-v2 geometry-qualified",
        "scope": "RETROSPECTIVE_METHOD_DEVELOPMENT_NOT_CONFIRMATION",
        "order": [
            "source_refit_proposal_hazard_forced_hold",
            "certified_branch_attenuation",
            "history_hsc",
        ],
        "theta": theta,
        "matched_risk_baseline_theta": baseline_theta,
        "history_lambda": lam,
        "hazard_risk": float(PRIMARY_RISK),
        "hazard_threshold": hazard_threshold,
        "hazard_forced_hold_rate": float(forced_hold.mean()),
        "branch_thresholds": thresholds,
        "persistence_cutoffs": persistence,
        "certificate_allowed_fraction": float(allowed[..., 1:].mean()),
        "components_core": components,
        "geometry_qualified": geometry,
        "hazard_reproduction_absolute_error": reproduction_error,
        "checks": checks,
        "pass": bool(all(checks.values())),
        "provenance": {
            "external_v2_previously_read": True,
            "target_used_for_fit_or_threshold_selection": False,
            "hazard_result_sha256": sha256_file(Path(args.hazard_result)),
            "branch_controller_sha256": sha256_file(Path(args.branch_controller)),
            "branch_model_sha256": sha256_file(
                Path(branch_frozen["provenance"]["model_path"])
            ),
            "tree_sha256": sha256_file(Path(args.tree)),
            "core_caches": [
                {"path": str(path), "sha256": sha256_file(path)} for path in paths
            ],
            "code_sha256": sha256_file(Path(__file__)),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--packed-root", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--hazard-result", required=True)
    ap.add_argument("--branch-controller", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    result = run(parser().parse_args())
    print(
        json.dumps(
            {
                "pass": result["pass"],
                "checks": result["checks"],
                "core_deltas": {
                    name: row["deltas"]
                    for name, row in result["components_core"].items()
                },
                "geometry_qualified": {
                    name: {
                        "aucst_delta": row["aucst_delta"],
                        "mean_wrong_delta": row["mean_wrong_delta"],
                        "pass": row["pass"],
                    }
                    for name, row in result["geometry_qualified"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
