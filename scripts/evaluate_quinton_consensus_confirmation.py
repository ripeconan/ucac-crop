#!/usr/bin/env python3
"""One-shot disjoint-field confirmation of frozen Quinton BESPA+persistence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ptcr.action_certificates import apply_certificate, consensus_mask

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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        return {key: np.asarray(cache[key]) for key in cache.files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-current", type=Path, required=True)
    parser.add_argument("--development-history", type=Path, required=True)
    parser.add_argument("--confirmation-current", type=Path, required=True)
    parser.add_argument("--confirmation-history", type=Path, required=True)
    parser.add_argument("--frozen-controller", type=Path, required=True)
    parser.add_argument("--frozen-certificate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"one-shot confirmation output exists: {args.output}")

    loader = _make_loader(
        argparse.Namespace(
            dataset="quinton",
            quinton_current=str(args.development_current),
            quinton_history=str(args.development_history),
        )
    )
    dev = load_npz(args.development_current)
    current_arrays = load_npz(args.confirmation_current)
    history_arrays = load_npz(args.confirmation_history)
    for key in ("field_ids", "labels", "previous_labels", "official_folds"):
        if not np.array_equal(current_arrays[key], history_arrays[key]):
            raise ValueError(f"confirmation expert mismatch: {key}")
    overlap = np.intersect1d(dev["field_ids"].astype(str), current_arrays["field_ids"].astype(str))
    if len(overlap):
        raise ValueError(f"development/confirmation overlap: {len(overlap)} fields")
    if str(current_arrays["sample_salt"].item()) != "quinton-confirm-v1":
        raise ValueError("unexpected confirmation sample salt")
    if int(current_arrays["excluded_field_count"].item()) != len(dev["field_ids"]):
        raise ValueError("confirmation exclusion count is not the full development sample")

    labels = current_arrays["labels"].astype(np.int64)
    previous = current_arrays["previous_labels"].astype(np.int64)
    groups = current_arrays["field_ids"].astype(str)
    current = _softmax32(current_arrays["logits"])
    history = _softmax32(history_arrays["logits"])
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
        raise ValueError("confirmation requires frozen persistence=3")
    device = torch.device(args.device)
    state = load_evidence_model(frozen["provenance"]["model_path"], device)
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32),
        y_thresholds=np.asarray(frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32),
    )
    geo = build_geometry(loader.hierarchy)
    scores, values = score_true_path_states(
        state, history, current, tables, geo, device, return_values=True
    )
    scores = calibrate_finite_scores(scores, calibrator)
    allowed = consensus_mask(
        tables, geo, np.asarray(loader.hierarchy.parent, dtype=np.int64), persistence=3
    )
    scores, values = apply_certificate(scores, values, allowed)

    thresholds = {
        family: float(certificate["thresholds"][family]["chosen"]["threshold"])
        for family in ("defer_only", "global", "branch_local")
    }
    results = {}
    reference_trajectory = _monotone_project(tables.global_nodes[0], geo)
    reference = trajectory_metrics_per_parcel(reference_trajectory, labels, geo)
    stable = previous_same_mask(previous + 1, labels)
    for family in ("defer_only", "global", "branch_local"):
        base = None if family == "defer_only" else thresholds["defer_only"]
        decision = "deepest" if family == "defer_only" else "risk_value"
        family_values = None if family == "defer_only" else values
        result = evaluate_frozen_controller(
            scores, tables, labels, previous + 1, geo, thresholds[family], family, oracle,
            base_threshold=base, decision_rule=decision, values=family_values,
        )
        rollout = rollout_controller(
            scores, tables, labels, geo, thresholds[family], family,
            base_threshold=base, decision_rule=decision, values=family_values,
        )
        per = rollout["metrics_per_parcel"]
        bootstrap = {}
        for metric in ("aucst", "mean_wrong", "early_aucst", "early_wrong"):
            bootstrap[metric] = paired_group_bootstrap_ci(
                per[metric] - reference[metric], groups,
                replicates=args.replicates, seed=20260730,
            )
        bootstrap["stable_aucst"] = paired_group_bootstrap_ci(
            per["aucst"][stable] - reference["aucst"][stable], groups[stable],
            replicates=args.replicates, seed=20260731,
        )
        results[family] = {**result, "paired_field_bootstrap": bootstrap}

    branch = results["branch_local"]
    gates = {
        "C1_aucst_at_least_0_005": branch["deltas"]["aucst_delta"] >= 0.005,
        "C2_wrong_at_most_0_002": branch["deltas"]["mean_wrong_delta"] <= 0.002,
        "C3_stable_at_least_minus_0_005": branch["deltas"]["stable_aucst_delta"] >= -0.005,
        "C4_branch_beyond_global_positive": (
            branch["deltas"]["aucst_delta"]
            > results["global"]["deltas"]["aucst_delta"]
        ),
    }
    payload = {
        "schema_version": 1,
        "experiment": "Frozen Quinton persistence-3 disjoint-field confirmation",
        "n_confirmation": len(labels),
        "development_confirmation_overlap": 0,
        "theta": theta,
        "persistence_cutoffs": 3,
        "thresholds": thresholds,
        "certificate_allowed_fraction": float(allowed[..., 1:].mean()),
        "results": results,
        "gates": gates,
        "verdict": "CONFIRMATION_PASS" if all(gates.values()) else "CONFIRMATION_FAIL",
        "limitations": [
            "same 2019 dataset; independent fields but not a new year/country",
            "one official OOF backbone model set; backbone-seed stability not assessed",
        ],
        "provenance": {
            "development_current_sha256": sha256_file(args.development_current),
            "development_history_sha256": sha256_file(args.development_history),
            "confirmation_current_sha256": sha256_file(args.confirmation_current),
            "confirmation_history_sha256": sha256_file(args.confirmation_history),
            "frozen_controller_sha256": sha256_file(args.frozen_controller),
            "frozen_certificate_sha256": sha256_file(args.frozen_certificate),
            "sample_salt": str(current_arrays["sample_salt"].item()),
            "confirmation_read_once": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "gates": gates,
        "branch": branch["deltas"],
        "branch_ci": branch["paired_field_bootstrap"],
    }, indent=2))


if __name__ == "__main__":
    main()
