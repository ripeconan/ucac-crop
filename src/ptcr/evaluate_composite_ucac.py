#!/usr/bin/env python3
"""Retrospective evaluation of the ordered two-head UCAC controller.

The proposal-hazard head gets first refusal and can force a one-cutoff hold.
When it does not veto, the certified branch action-risk/value head may select a
prior-attenuated action.  Exact history HSC remains the final fallback.  Both
heads and every threshold must be frozen source artifacts.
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
    aggregate_metrics,
    build_geometry,
    predict_probe,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from .branch_local_prior_controller import (
    RiskCalibrator,
    calibrate_finite_scores,
    load_evidence_model,
    paired_group_bootstrap_ci,
    rollout_controller,
    score_true_path_states,
)
from .export_catcrops_hazard_logits import sha256_file
from .probe_catcrops_cair import CausalRiskProbe
from .rich_action_oracle import CandidateTables, solve_rich_action_oracles
from .run_branch_local_prior_controller import _make_loader, _softmax32
from .run_paired_hazard_controller import _controller_features, _load_npz


def _load_target_members(
    root: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    current_members = []
    history_members = []
    reference: dict[str, np.ndarray] | None = None
    provenance = []
    for seed in (0, 7, 42):
        current_path = root / f"seed{seed}_current.npz"
        history_path = root / f"seed{seed}_history.npz"
        current = _load_npz(current_path)
        history = _load_npz(history_path)
        for key in ("labels", "previous_labels", "field_ids"):
            if not np.array_equal(current[key], history[key]):
                raise ValueError(f"target current/history mismatch: seed={seed}, key={key}")
            if reference is not None and not np.array_equal(reference[key], current[key]):
                raise ValueError(f"target members are not aligned: seed={seed}, key={key}")
        reference = current if reference is None else reference
        current_members.append(_softmax32(current["logits"]))
        history_members.append(_softmax32(history["logits"]))
        provenance.extend(
            [
                {"path": str(current_path), "sha256": sha256_file(current_path)},
                {"path": str(history_path), "sha256": sha256_file(history_path)},
            ]
        )
    assert reference is not None
    return np.stack(current_members), np.stack(history_members), reference, provenance


def _hazard_scores(
    checkpoint_path: Path,
    features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    expected = int(features.shape[-1])
    if len(checkpoint["feature_names"]) != expected:
        raise ValueError("hazard feature contract changed")
    model = CausalRiskProbe(expected)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    score = predict_probe(
        model,
        features.reshape(-1, expected),
        np.asarray(checkpoint["mean"], dtype=np.float32),
        np.asarray(checkpoint["scale"], dtype=np.float32),
        device,
    )
    return score.reshape(features.shape[:2])


def _delta(
    candidate: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    stable: np.ndarray,
) -> dict[str, float]:
    result = {
        f"{key}_delta": float(np.mean(candidate[key] - reference[key]))
        for key in ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")
    }
    result["stable_aucst_delta"] = float(
        np.mean(candidate["aucst"][stable] - reference["aucst"][stable])
    )
    return result


def _summarize(
    per: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    stable: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    delta = _delta(per, reference, stable)
    aucst_difference = per["aucst"] - reference["aucst"]
    wrong_difference = per["mean_wrong"] - reference["mean_wrong"]
    return {
        "reference": aggregate_metrics(reference),
        "method": aggregate_metrics(per),
        "deltas": delta,
        "paired_group_bootstrap": {
            "aucst_delta": paired_group_bootstrap_ci(
                aucst_difference, groups, replicates=2000, seed=seed
            ),
            "mean_wrong_delta": paired_group_bootstrap_ci(
                wrong_difference, groups, replicates=2000, seed=seed + 1
            ),
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite composite UCAC result: {output}")
    device = torch.device(args.device)
    branch_frozen = json.loads(Path(args.branch_controller).read_text(encoding="utf-8"))
    certificate = json.loads(Path(args.branch_certificate).read_text(encoding="utf-8"))
    hazard_frozen = json.loads(Path(args.hazard_result).read_text(encoding="utf-8"))
    persistence = int(certificate["persistence_cutoffs"])
    if persistence != 3:
        raise ValueError("the unified audit is frozen to persistence=3")
    hazard_choice = hazard_frozen["source"]["matched_risk_choices"][args.hazard_risk]
    if hazard_choice["source"] == "vanilla_hsc":
        raise ValueError("frozen hazard artifact selected no learned controller")
    hazard_threshold = float(hazard_choice["veto_threshold"])

    loader = _make_loader(
        argparse.Namespace(
            dataset="quinton",
            quinton_current=args.development_current,
            quinton_history=args.development_history,
            quinton_tree=args.tree,
        )
    )
    current_members, history_members, arrays, target_provenance = _load_target_members(
        Path(args.target_root)
    )
    current = current_members.mean(axis=0)
    history = history_members.mean(axis=0)
    labels = arrays["labels"].astype(np.int64)
    previous = arrays["previous_labels"].astype(np.int64)
    groups = arrays["field_ids"].astype(str)
    features = _controller_features(
        current_members, history_members, previous, loader.hierarchy
    )
    proposal_hazard = _hazard_scores(Path(args.hazard_model), features, device)
    forced_hold = proposal_hazard >= hazard_threshold

    theta = float(loader.provenance["theta_selection"]["chosen"]["theta"])
    solved = solve_rich_action_oracles(
        history, current, labels, loader.hierarchy, theta, batch_size=4096
    )
    tables = solved["candidate_tables"]
    assert isinstance(tables, CandidateTables)
    geo = build_geometry(loader.hierarchy)
    state = load_evidence_model(branch_frozen["provenance"]["model_path"], device)
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(
            branch_frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32
        ),
        y_thresholds=np.asarray(
            branch_frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32
        ),
    )
    action_scores, action_values = score_true_path_states(
        state, history, current, tables, geo, device, return_values=True
    )
    action_scores = calibrate_finite_scores(action_scores, calibrator)
    allowed = consensus_mask(
        tables,
        geo,
        np.asarray(loader.hierarchy.parent, dtype=np.int64),
        persistence,
    )
    action_scores, action_values = apply_certificate(
        action_scores, action_values, allowed
    )
    thresholds = {
        family: float(certificate["thresholds"][family]["chosen"]["threshold"])
        for family in ("defer_only", "global", "branch_local")
    }

    reference_trajectory = _monotone_project(tables.global_nodes[0], geo)
    reference = trajectory_metrics_per_parcel(reference_trajectory, labels, geo)
    stable = previous_same_mask(previous + 1, labels)
    branch_rollout = rollout_controller(
        action_scores,
        tables,
        labels,
        geo,
        thresholds["branch_local"],
        "branch_local",
        base_threshold=thresholds["defer_only"],
        decision_rule="risk_value",
        values=action_values,
    )
    hazard_rollout = rollout_controller(
        action_scores,
        tables,
        labels,
        geo,
        -1.0,
        "branch_local",
        base_threshold=1.0,
        decision_rule="risk_value",
        values=action_values,
        forced_hold_mask=forced_hold,
    )
    composite_rollout = rollout_controller(
        action_scores,
        tables,
        labels,
        geo,
        thresholds["branch_local"],
        "branch_local",
        base_threshold=thresholds["defer_only"],
        decision_rule="risk_value",
        values=action_values,
        forced_hold_mask=forced_hold,
    )
    component = {
        "hazard_only": _summarize(
            hazard_rollout["metrics_per_parcel"], reference, stable, groups, 20260731
        ),
        "branch_only": _summarize(
            branch_rollout["metrics_per_parcel"], reference, stable, groups, 20260733
        ),
        "composite": _summarize(
            composite_rollout["metrics_per_parcel"], reference, stable, groups, 20260735
        ),
    }
    composite = component["composite"]
    gain = float(composite["deltas"]["aucst_delta"])
    best_component = max(
        component["hazard_only"]["deltas"]["aucst_delta"],
        component["branch_only"]["deltas"]["aucst_delta"],
    )
    checks = {
        "aucst_delta_at_least_0p005": gain >= 0.005,
        "wrong_delta_at_most_0p002": (
            composite["deltas"]["mean_wrong_delta"] <= 0.002
        ),
        "previous_same_at_least_minus_0p005": (
            composite["deltas"]["stable_aucst_delta"] >= -0.005
        ),
        "aucst_ci_lower_positive": (
            composite["paired_group_bootstrap"]["aucst_delta"]["ci95"][0] > 0
        ),
        "synergy_beyond_best_component_at_least_0p0005": (
            gain >= best_component + 0.0005
        ),
    }
    payload = {
        "schema_version": 1,
        "experiment": "ordered two-head unified counterfactual action controller",
        "scope": "RETROSPECTIVE_METHOD_DEVELOPMENT_NOT_CONFIRMATION",
        "order": ["proposal_hazard_forced_hold", "certified_branch_attenuation", "history_hsc"],
        "theta": theta,
        "hazard_risk": float(args.hazard_risk),
        "hazard_threshold": hazard_threshold,
        "hazard_forced_hold_rate": float(forced_hold.mean()),
        "branch_thresholds": thresholds,
        "persistence_cutoffs": persistence,
        "certificate_allowed_fraction": float(allowed[..., 1:].mean()),
        "components": component,
        "checks": checks,
        "pass": bool(all(checks.values())),
        "provenance": {
            "target_used_for_fit_or_threshold_selection": False,
            "hazard_result_sha256": sha256_file(Path(args.hazard_result)),
            "hazard_model_sha256": sha256_file(Path(args.hazard_model)),
            "branch_controller_sha256": sha256_file(Path(args.branch_controller)),
            "branch_certificate_sha256": sha256_file(Path(args.branch_certificate)),
            "branch_model_sha256": sha256_file(
                Path(branch_frozen["provenance"]["model_path"])
            ),
            "tree_sha256": sha256_file(Path(args.tree)),
            "target_caches": target_provenance,
            "code_sha256": sha256_file(Path(__file__)),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--development-current", required=True)
    ap.add_argument("--development-history", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--target-root", required=True)
    ap.add_argument("--hazard-result", required=True)
    ap.add_argument("--hazard-model", required=True)
    ap.add_argument("--hazard-risk", choices=("0.02", "0.04", "0.06", "0.08"), default="0.08")
    ap.add_argument("--branch-controller", required=True)
    ap.add_argument("--branch-certificate", required=True)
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
                "hazard_forced_hold_rate": result["hazard_forced_hold_rate"],
                "components": {
                    key: value["deltas"] for key, value in result["components"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
