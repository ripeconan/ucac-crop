#!/usr/bin/env python3
"""Secondary official-fold decomposition of the frozen Quinton confirmation."""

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
    load_evidence_model,
    paired_group_bootstrap_ci,
    rollout_controller,
    score_true_path_states,
)
from ptcr.export_catcrops_hazard_logits import sha256_file
from ptcr.rich_action_oracle import CandidateTables, solve_rich_action_oracles
from ptcr.run_branch_local_prior_controller import _make_loader, _softmax32

METRICS = ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")


def _delta_summary(
    candidate: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    mask: np.ndarray,
    stable: np.ndarray,
    groups: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    stable_mask = mask & stable
    deltas = {
        f"{metric}_delta": float(np.mean(candidate[metric][mask] - reference[metric][mask]))
        for metric in METRICS
    }
    deltas["stable_aucst_delta"] = (
        float(np.mean(candidate["aucst"][stable_mask] - reference["aucst"][stable_mask]))
        if stable_mask.any()
        else None
    )
    bootstrap = {
        metric: paired_group_bootstrap_ci(
            candidate[metric][mask] - reference[metric][mask],
            groups[mask],
            replicates=replicates,
            seed=seed + index,
        )
        for index, metric in enumerate(("aucst", "mean_wrong", "early_aucst"))
    }
    if stable_mask.any():
        bootstrap["stable_aucst"] = paired_group_bootstrap_ci(
            candidate["aucst"][stable_mask] - reference["aucst"][stable_mask],
            groups[stable_mask],
            replicates=replicates,
            seed=seed + 10,
        )
    return {
        "n_fields": int(mask.sum()),
        "n_previous_same": int(stable_mask.sum()),
        "deltas": deltas,
        "paired_field_bootstrap": bootstrap,
    }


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
        raise FileExistsError(args.output)

    loader = _make_loader(
        argparse.Namespace(
            dataset="quinton",
            quinton_current=str(args.development_current),
            quinton_history=str(args.development_history),
        )
    )
    current_arrays = load_npz(args.confirmation_current)
    history_arrays = load_npz(args.confirmation_history)
    for key in ("field_ids", "labels", "previous_labels", "official_folds"):
        if not np.array_equal(current_arrays[key], history_arrays[key]):
            raise ValueError(f"confirmation expert mismatch: {key}")

    labels = current_arrays["labels"].astype(np.int64)
    previous = current_arrays["previous_labels"].astype(np.int64)
    groups = current_arrays["field_ids"].astype(str)
    folds = current_arrays["official_folds"].astype(np.int64)
    if set(np.unique(folds).tolist()) != set(range(5)):
        raise ValueError("expected all five official folds")
    current = _softmax32(current_arrays["logits"])
    history = _softmax32(history_arrays["logits"])
    theta = float(loader.provenance["theta_selection"]["chosen"]["theta"])
    solved = solve_rich_action_oracles(
        history, current, labels, loader.hierarchy, theta, batch_size=4096
    )
    tables = solved["candidate_tables"]
    if not isinstance(tables, CandidateTables):
        raise TypeError("candidate table reconstruction failed")

    frozen = json.loads(args.frozen_controller.read_text(encoding="utf-8"))
    certificate = json.loads(args.frozen_certificate.read_text(encoding="utf-8"))
    if int(certificate["persistence_cutoffs"]) != 3:
        raise ValueError("fold audit requires the frozen persistence-3 certificate")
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

    reference_trajectory = _monotone_project(tables.global_nodes[0], geo)
    reference = trajectory_metrics_per_parcel(reference_trajectory, labels, geo)
    stable = previous_same_mask(previous + 1, labels)
    candidates: dict[str, dict[str, np.ndarray]] = {}
    for family in ("global", "branch_local"):
        rollout = rollout_controller(
            scores,
            tables,
            labels,
            geo,
            thresholds[family],
            family,
            base_threshold=thresholds["defer_only"],
            decision_rule="risk_value",
            values=values,
        )
        candidates[family] = rollout["metrics_per_parcel"]

    rows: dict[str, object] = {}
    all_pass = True
    for fold in range(5):
        mask = folds == fold
        families = {
            family: _delta_summary(
                metrics,
                reference,
                mask,
                stable,
                groups,
                replicates=args.replicates,
                seed=20260730 + fold * 100 + family_index * 20,
            )
            for family_index, (family, metrics) in enumerate(candidates.items())
        }
        branch = families["branch_local"]["deltas"]
        global_delta = families["global"]["deltas"]["aucst_delta"]
        gates = {
            "F1_positive_aucst": branch["aucst_delta"] > 0.0,
            "F2_wrong_at_most_0_002": branch["mean_wrong_delta"] <= 0.002,
            "F3_stable_at_least_minus_0_005": (
                branch["stable_aucst_delta"] is not None and branch["stable_aucst_delta"] >= -0.005
            ),
        }
        all_pass &= all(gates.values())
        rows[str(fold)] = {
            "families": families,
            "gates": gates,
            "branch_beyond_global": branch["aucst_delta"] > global_delta,
        }

    payload = {
        "schema_version": 1,
        "experiment": "Secondary Quinton official-fold confirmation stability audit",
        "status": "FOLD_STABILITY_PASS" if all_pass else "FOLD_STABILITY_FAIL",
        "n_fields": len(labels),
        "theta": theta,
        "persistence_cutoffs": 3,
        "thresholds": thresholds,
        "folds": rows,
        "screen": {
            "requires_all_five_positive_and_safe": True,
            "all_five_pass": bool(all_pass),
            "branch_beyond_global_is_reported_not_gated": True,
        },
        "limitations": [
            "secondary decomposition of an already-read confirmation set",
            "official folds are data perturbations, not independent initialization seeds",
        ],
        "provenance": {
            "confirmation_current_sha256": sha256_file(args.confirmation_current),
            "confirmation_history_sha256": sha256_file(args.confirmation_history),
            "frozen_controller_sha256": sha256_file(args.frozen_controller),
            "frozen_certificate_sha256": sha256_file(args.frozen_certificate),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": payload["status"],
                "folds": {
                    fold: {
                        "branch_deltas": row["families"]["branch_local"]["deltas"],
                        "gates": row["gates"],
                        "branch_beyond_global": row["branch_beyond_global"],
                    }
                    for fold, row in rows.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
