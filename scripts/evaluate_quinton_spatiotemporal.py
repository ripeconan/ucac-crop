#!/usr/bin/env python3
"""Evaluate one frozen Quinton member on the locked 2020/fold-4 endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ptcr.action_certificates import apply_certificate, consensus_mask
from evaluate_quinton_consensus_confirmation import load_npz

from ptcr.actionability_probe import (
    _monotone_project,
    build_geometry,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from ptcr.branch_local_prior_controller import (
    RiskCalibrator,
    calibrate_finite_scores,
    evaluate_frozen_controller,
    load_evidence_model,
    paired_group_bootstrap_ci,
    rollout_controller,
    score_true_path_states,
)
from ptcr.export_catcrops_hazard_logits import sha256_file
from ptcr.rich_action_oracle import CandidateTables, OracleResult, solve_rich_action_oracles
from ptcr.run_branch_local_prior_controller import _make_loader, _softmax32


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--member", required=True)
    parser.add_argument("--development-current", type=Path, required=True)
    parser.add_argument("--development-history", type=Path, required=True)
    parser.add_argument("--evaluation-current", type=Path, required=True)
    parser.add_argument("--evaluation-history", type=Path, required=True)
    parser.add_argument("--quinton-tree", type=Path, required=True)
    parser.add_argument("--frozen-controller", type=Path, required=True)
    parser.add_argument("--frozen-certificate", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"one-shot temporal output exists: {args.output}")

    authorization = json.loads(args.authorization.read_text(encoding="utf-8"))
    if authorization.get("allow_2020_export") is not True:
        raise ValueError("authorization does not permit the locked endpoint")
    if args.member not in authorization["members"]:
        raise ValueError(f"member is absent from authorization: {args.member}")
    frozen_hashes = authorization["members"][args.member]
    expected_hashes = {
        "development_current_sha256": sha256_file(args.development_current),
        "development_history_sha256": sha256_file(args.development_history),
        "controller_sha256": sha256_file(args.frozen_controller),
        "certificate_sha256": sha256_file(args.frozen_certificate),
    }
    for key, value in expected_hashes.items():
        if frozen_hashes.get(key) != value:
            raise ValueError(f"authorization hash mismatch for {key}")
    if authorization["tree_sha256"] != sha256_file(args.quinton_tree):
        raise ValueError("authorization tree hash mismatch")

    loader = _make_loader(
        argparse.Namespace(
            dataset="quinton",
            quinton_current=str(args.development_current),
            quinton_history=str(args.development_history),
            quinton_tree=str(args.quinton_tree),
        )
    )
    development = load_npz(args.development_current)
    current_arrays = load_npz(args.evaluation_current)
    history_arrays = load_npz(args.evaluation_history)
    for key in (
        "field_ids",
        "labels",
        "previous_labels",
        "official_folds",
        "year",
        "field_ids_sha256",
        "locked_2020_authorization_sha256",
    ):
        if not np.array_equal(current_arrays[key], history_arrays[key]):
            raise ValueError(f"evaluation expert mismatch: {key}")
    if str(current_arrays["year"].item()) != "2020":
        raise ValueError("locked evaluation cache is not 2020")
    if set(current_arrays["official_folds"].astype(int).tolist()) != {4}:
        raise ValueError("locked evaluation cache is not exclusively fold 4")
    authorization_sha = sha256_file(args.authorization)
    if str(current_arrays["locked_2020_authorization_sha256"].item()) != authorization_sha:
        raise ValueError("evaluation cache was not produced under this authorization")
    overlap = np.intersect1d(
        development["field_ids"].astype(str), current_arrays["field_ids"].astype(str)
    )
    if len(overlap):
        raise ValueError(f"fold3/fold4 identity overlap: {len(overlap)}")

    labels = current_arrays["labels"].astype(np.int64)
    previous = current_arrays["previous_labels"].astype(np.int64)
    groups = current_arrays["field_ids"].astype(str)
    current = _softmax32(current_arrays["logits"].copy())
    history = _softmax32(history_arrays["logits"].copy())
    theta = float(loader.provenance["theta_selection"]["chosen"]["theta"])
    solved = solve_rich_action_oracles(
        history, current, labels, loader.hierarchy, theta, batch_size=4096
    )
    tables = solved["candidate_tables"]
    oracle = solved["branch_local_attenuation"]
    assert isinstance(tables, CandidateTables) and isinstance(oracle, OracleResult)

    frozen = json.loads(args.frozen_controller.read_text(encoding="utf-8"))
    certificate = json.loads(args.frozen_certificate.read_text(encoding="utf-8"))
    if int(certificate["persistence_cutoffs"]) != 3:
        raise ValueError("temporal evaluation requires frozen persistence=3")
    device = torch.device(args.device)
    state = load_evidence_model(frozen["provenance"]["model_path"], device)
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(
            frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32
        ),
        y_thresholds=np.asarray(
            frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32
        ),
    )
    geo = build_geometry(loader.hierarchy)
    scores, values = score_true_path_states(
        state, history, current, tables, geo, device, return_values=True
    )
    scores = calibrate_finite_scores(scores, calibrator)
    allowed = consensus_mask(
        tables,
        geo,
        np.asarray(loader.hierarchy.parent, dtype=np.int64),
        persistence=3,
    )
    scores, values = apply_certificate(scores, values, allowed)

    thresholds = {
        family: float(certificate["thresholds"][family]["chosen"]["threshold"])
        for family in ("defer_only", "global", "branch_local")
    }
    reference_trajectory = _monotone_project(tables.global_nodes[0], geo)
    reference = trajectory_metrics_per_parcel(reference_trajectory, labels, geo)
    stable = previous_same_mask(previous + 1, labels)
    results = {}
    for family in ("defer_only", "global", "branch_local"):
        base = None if family == "defer_only" else thresholds["defer_only"]
        decision = "deepest" if family == "defer_only" else "risk_value"
        family_values = None if family == "defer_only" else values
        result = evaluate_frozen_controller(
            scores,
            tables,
            labels,
            previous + 1,
            geo,
            thresholds[family],
            family,
            oracle,
            base_threshold=base,
            decision_rule=decision,
            values=family_values,
        )
        rollout = rollout_controller(
            scores,
            tables,
            labels,
            geo,
            thresholds[family],
            family,
            base_threshold=base,
            decision_rule=decision,
            values=family_values,
        )
        per = rollout["metrics_per_parcel"]
        bootstrap = {
            metric: paired_group_bootstrap_ci(
                per[metric] - reference[metric],
                groups,
                replicates=args.replicates,
                seed=20260730,
            )
            for metric in ("aucst", "mean_wrong", "early_aucst", "early_wrong")
        }
        bootstrap["stable_aucst"] = paired_group_bootstrap_ci(
            per["aucst"][stable] - reference["aucst"][stable],
            groups[stable],
            replicates=args.replicates,
            seed=20260731,
        )
        results[family] = {**result, "paired_field_bootstrap": bootstrap}

    branch = results["branch_local"]
    gates = {
        "positive_aucst": branch["deltas"]["aucst_delta"] > 0,
        "wrong_at_most_0_002": branch["deltas"]["mean_wrong_delta"] <= 0.002,
        "stable_at_least_minus_0_005": (
            branch["deltas"]["stable_aucst_delta"] >= -0.005
        ),
    }
    payload = {
        "schema_version": 1,
        "experiment": "Quinton frozen spatiotemporal robustness evaluation",
        "member": args.member,
        "year": 2020,
        "official_fold": 4,
        "n_evaluation": len(labels),
        "development_evaluation_overlap": 0,
        "theta": theta,
        "persistence_cutoffs": 3,
        "thresholds": thresholds,
        "certificate_allowed_fraction": float(allowed[..., 1:].mean()),
        "results": results,
        "stability_gates": gates,
        "passes_member_stability": all(gates.values()),
        "provenance": {
            **expected_hashes,
            "evaluation_current_sha256": sha256_file(args.evaluation_current),
            "evaluation_history_sha256": sha256_file(args.evaluation_history),
            "tree_sha256": sha256_file(args.quinton_tree),
            "authorization_sha256": authorization_sha,
            "locked_2020_read_once": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "member": args.member,
                "gates": gates,
                "branch": branch["deltas"],
                "branch_ci": branch["paired_field_bootstrap"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
