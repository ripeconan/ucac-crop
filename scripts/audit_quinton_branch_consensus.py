#!/usr/bin/env python3
"""Development audit of a robust branch-consensus certificate for BESPA.

The certificate is label-free: at a held node, an alternative attenuation
action is eligible only when the alpha=1 history endpoint and alpha=0 current
endpoint enter the same immediate child.  This treats alpha in [0,1] as an
uncertainty set over prior strength and refuses actions with branch ambiguity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ptcr.actionability_probe import (
    _monotone_project,
    build_geometry,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from ptcr.action_certificates import apply_certificate, consensus_mask
from ptcr.branch_local_prior_controller import (
    RiskCalibrator,
    calibrate_finite_scores,
    evaluate_frozen_controller,
    load_evidence_model,
    paired_group_bootstrap_ci,
    rollout_controller,
    score_true_path_states,
    select_controller_threshold,
)
from ptcr.rich_action_oracle import CandidateTables, OracleResult, solve_rich_action_oracles
from ptcr.run_branch_local_prior_controller import _make_loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="quinton",
        choices=("quinton", "catcrops", "nrw", "sandboxnl"),
    )
    parser.add_argument("--current")
    parser.add_argument("--history")
    parser.add_argument("--quinton-tree")
    parser.add_argument("--frozen-controller", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--persistence", type=int, default=1)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument(
        "--thresholds-from",
        type=Path,
        help=(
            "reuse a completed certificate's frozen selection thresholds and "
            "rerun evaluation/bootstrap only"
        ),
    )
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--evaluation-seed", type=int)
    parser.add_argument("--nrw-model-root")
    parser.add_argument("--nrw-packed")
    parser.add_argument("--nrw-tree")
    parser.add_argument("--nrw-gate")
    parser.add_argument("--sandbox-model-root")
    parser.add_argument("--sandbox-metadata")
    parser.add_argument("--sandbox-hcat")
    parser.add_argument("--sandbox-gate")
    parser.add_argument("--cat-model-root")
    parser.add_argument("--cat-tree")
    parser.add_argument("--cat-frozen")
    args = parser.parse_args()
    loader_args = argparse.Namespace(
        dataset=args.dataset,
        quinton_current=args.current,
        quinton_history=args.history,
        quinton_tree=args.quinton_tree,
        nrw_model_root=args.nrw_model_root,
        nrw_packed=args.nrw_packed,
        nrw_tree=args.nrw_tree,
        nrw_gate=args.nrw_gate,
        sandbox_model_root=args.sandbox_model_root,
        sandbox_metadata=args.sandbox_metadata,
        sandbox_hcat=args.sandbox_hcat,
        sandbox_gate=args.sandbox_gate,
        cat_model_root=args.cat_model_root,
        cat_tree=args.cat_tree,
        cat_frozen=args.cat_frozen,
    )
    loader = _make_loader(loader_args)
    frozen = json.loads(Path(args.frozen_controller).read_text(encoding="utf-8"))
    if frozen["dataset"] != loader.dataset:
        raise ValueError("frozen controller and requested dataset differ")
    if int(frozen.get("selection_seed", 0)) != args.selection_seed:
        raise ValueError("frozen controller selection seed does not match requested seed")
    evaluation_seed = (
        args.selection_seed if args.evaluation_seed is None else args.evaluation_seed
    )
    device = torch.device(args.device)
    state = load_evidence_model(frozen["provenance"]["model_path"], device)
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32),
        y_thresholds=np.asarray(frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32),
    )
    geo = build_geometry(loader.hierarchy)
    parent = np.asarray(loader.hierarchy.parent, dtype=np.int64)

    threshold_source = None
    if args.thresholds_from is not None:
        prior = json.loads(args.thresholds_from.read_text(encoding="utf-8"))
        if (
            prior.get("dataset") != loader.dataset
            or int(prior.get("selection_seed", -1)) != args.selection_seed
            or int(prior.get("persistence_cutoffs", -1)) != args.persistence
        ):
            raise ValueError("threshold-source certificate does not match this run")
        thresholds = prior["thresholds"]
        selection_allowed_fraction = float(prior["selection_allowed_fraction"])
        threshold_source = {
            "path": str(args.thresholds_from),
            "sha256": hashlib.sha256(args.thresholds_from.read_bytes()).hexdigest(),
            "selection_recomputed": False,
        }
    else:
        selection = loader.load_seed(args.selection_seed, "selection")
        selection_solved = solve_rich_action_oracles(
            selection.history,
            selection.current,
            selection.labels,
            loader.hierarchy,
            selection.theta,
        )
        selection_tables = selection_solved["candidate_tables"]
        assert isinstance(selection_tables, CandidateTables)
        selection_scores, selection_values = score_true_path_states(
            state,
            selection.history,
            selection.current,
            selection_tables,
            geo,
            device,
            return_values=True,
        )
        selection_scores = calibrate_finite_scores(selection_scores, calibrator)
        selection_allowed = consensus_mask(
            selection_tables, geo, parent, args.persistence
        )
        selection_allowed_fraction = float(selection_allowed[..., 1:].mean())
        selection_scores, selection_values = apply_certificate(
            selection_scores, selection_values, selection_allowed
        )
        thresholds = {}
        thresholds["defer_only"] = select_controller_threshold(
            selection_scores,
            selection_tables,
            selection.labels,
            selection.previous_one_based,
            geo,
            "defer_only",
            decision_rule="deepest",
            groups=selection.groups,
        )
        base_threshold = float(thresholds["defer_only"]["chosen"]["threshold"])
        for family in ("global", "branch_local"):
            thresholds[family] = select_controller_threshold(
                selection_scores,
                selection_tables,
                selection.labels,
                selection.previous_one_based,
                geo,
                family,
                base_threshold=base_threshold,
                decision_rule="risk_value",
                values=selection_values,
                groups=selection.groups,
            )

    evaluation = loader.load_seed(evaluation_seed, "evaluation")
    evaluation_solved = solve_rich_action_oracles(
        evaluation.history,
        evaluation.current,
        evaluation.labels,
        loader.hierarchy,
        evaluation.theta,
    )
    evaluation_tables = evaluation_solved["candidate_tables"]
    evaluation_oracle = evaluation_solved["branch_local_attenuation"]
    assert isinstance(evaluation_tables, CandidateTables)
    assert isinstance(evaluation_oracle, OracleResult)
    evaluation_scores, evaluation_values = score_true_path_states(
        state,
        evaluation.history,
        evaluation.current,
        evaluation_tables,
        geo,
        device,
        return_values=True,
    )
    evaluation_scores = calibrate_finite_scores(evaluation_scores, calibrator)
    evaluation_allowed = consensus_mask(
        evaluation_tables, geo, parent, args.persistence
    )
    evaluation_scores, evaluation_values = apply_certificate(
        evaluation_scores, evaluation_values, evaluation_allowed
    )
    results = {}
    reference_trajectory = _monotone_project(evaluation_tables.global_nodes[0], geo)
    reference_per = trajectory_metrics_per_parcel(
        reference_trajectory, evaluation.labels, geo
    )
    stable = previous_same_mask(evaluation.previous_one_based, evaluation.labels)
    for family in ("defer_only", "global", "branch_local"):
        threshold = float(thresholds[family]["chosen"]["threshold"])
        base_threshold = (
            None
            if family == "defer_only"
            else float(thresholds["defer_only"]["chosen"]["threshold"])
        )
        decision_rule = "deepest" if family == "defer_only" else "risk_value"
        family_values = None if family == "defer_only" else evaluation_values
        results[family] = evaluate_frozen_controller(
            evaluation_scores,
            evaluation_tables,
            evaluation.labels,
            evaluation.previous_one_based,
            geo,
            threshold,
            family,
            evaluation_oracle,
            base_threshold=base_threshold,
            decision_rule=decision_rule,
            values=family_values,
        )
        rollout = rollout_controller(
            evaluation_scores,
            evaluation_tables,
            evaluation.labels,
            geo,
            threshold,
            family,
            base_threshold=base_threshold,
            decision_rule=decision_rule,
            values=family_values,
        )["metrics_per_parcel"]
        seed_offset = {"defer_only": 0, "global": 100, "branch_local": 200}[family]
        results[family]["paired_group_bootstrap"] = {
            "aucst_delta": paired_group_bootstrap_ci(
                rollout["aucst"] - reference_per["aucst"],
                evaluation.groups,
                replicates=args.bootstrap_replicates,
                seed=20260730 + evaluation_seed + seed_offset,
            ),
            "mean_wrong_delta": paired_group_bootstrap_ci(
                rollout["mean_wrong"] - reference_per["mean_wrong"],
                evaluation.groups,
                replicates=args.bootstrap_replicates,
                seed=20261730 + evaluation_seed + seed_offset,
            ),
            "stable_aucst_delta": paired_group_bootstrap_ci(
                rollout["aucst"][stable] - reference_per["aucst"][stable],
                evaluation.groups[stable],
                replicates=args.bootstrap_replicates,
                seed=20262730 + evaluation_seed + seed_offset,
            ),
        }
    payload = {
        "schema_version": 1,
        "experiment": f"{loader.dataset} development branch-consensus certificate",
        "dataset": loader.dataset,
        "selection_seed": args.selection_seed,
        "evaluation_seed": evaluation_seed,
        "scope": "retrospective_development_replication_not_confirmation",
        "certificate": "history/current alpha endpoints must enter same immediate held-node child",
        "persistence_cutoffs": args.persistence,
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_unit": "evaluation_group",
        "selection_allowed_fraction": selection_allowed_fraction,
        "evaluation_allowed_fraction": float(evaluation_allowed[..., 1:].mean()),
        "thresholds": thresholds,
        "threshold_source": threshold_source,
        "evaluation": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "selection_allowed_fraction": payload["selection_allowed_fraction"],
                "chosen": {key: value["chosen"] for key, value in thresholds.items()},
                "evaluation": {key: value["deltas"] for key, value in results.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
