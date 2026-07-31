#!/usr/bin/env python3
"""Retrospective utility--risk frontier for a frozen BESPA scorer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import (
    _monotone_project,
    build_geometry,
    previous_same_mask,
    trajectory_metrics_per_parcel,
)
from .branch_local_prior_controller import (
    RISK_THRESHOLDS,
    RiskCalibrator,
    calibrate_finite_scores,
    load_evidence_model,
    rollout_controller,
    score_true_path_states,
    simultaneous_group_bootstrap_bounds,
)
from .export_catcrops_hazard_logits import sha256_file
from .rich_action_oracle import CandidateTables, OracleResult, solve_rich_action_oracles
from .run_branch_local_prior_controller import SEEDS, _make_loader


def pareto_mask(utility: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """Maximise utility and minimise risk; retain ties."""

    utility = np.asarray(utility, dtype=np.float64)
    risk = np.asarray(risk, dtype=np.float64)
    if utility.shape != risk.shape or utility.ndim != 1:
        raise ValueError("Pareto arrays differ")
    keep = np.ones(len(utility), dtype=bool)
    for index in range(len(utility)):
        dominated = (
            (utility >= utility[index])
            & (risk <= risk[index])
            & ((utility > utility[index]) | (risk < risk[index]))
        )
        keep[index] = not dominated.any()
    return keep


def _commit() -> str:
    value = os.environ.get("PTCR_CODE_COMMIT", "").strip().lower()
    if len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError("PTCR_CODE_COMMIT must pin the tradeoff-audit commit")
    return value


def _code_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(__file__).with_name("branch_local_prior_controller.py"),
        Path(__file__).with_name("run_branch_local_prior_controller.py"),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    frozen_path = Path(args.frozen_result)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen["provenance"].get("target_or_locked_holdout_read") is not False:
        raise ValueError("frozen controller does not prove holdout isolation")
    loader = _make_loader(args)
    if loader.dataset != frozen["dataset"]:
        raise ValueError("frozen result and requested dataset differ")
    model_path = Path(frozen["provenance"]["model_path"])
    if sha256_file(model_path) != frozen["provenance"]["model_sha256"]:
        raise ValueError("frozen model hash drifted")
    state = load_evidence_model(model_path, device)
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32),
        y_thresholds=np.asarray(frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32),
    )
    selected_threshold = float(
        frozen["threshold_selection"]["branch_local"]["chosen"]["threshold"]
    )
    base_threshold = float(
        frozen["threshold_selection"]["defer_only"]["chosen"]["threshold"]
    )
    geo = build_geometry(loader.hierarchy)
    evaluations: dict[str, Any] = {}
    for seed in SEEDS:
        print(f"tradeoff audit seed={seed}", flush=True)
        evaluation = loader.load_seed(seed, "evaluation")
        solved = solve_rich_action_oracles(
            evaluation.history,
            evaluation.current,
            evaluation.labels,
            loader.hierarchy,
            evaluation.theta,
            batch_size=args.oracle_batch_size,
        )
        tables = solved["candidate_tables"]
        oracle = solved["branch_local_attenuation"]
        assert isinstance(tables, CandidateTables) and isinstance(oracle, OracleResult)
        risk, value = score_true_path_states(
            state,
            evaluation.history,
            evaluation.current,
            tables,
            geo,
            device,
            return_values=True,
        )
        risk = calibrate_finite_scores(risk, calibrator)
        reference = trajectory_metrics_per_parcel(
            _monotone_project(tables.global_nodes[0], geo), evaluation.labels, geo,
        )
        stable = previous_same_mask(evaluation.previous_one_based, evaluation.labels)
        aucst_columns = []
        wrong_columns = []
        stable_columns = []
        action_rate = []
        for threshold in RISK_THRESHOLDS:
            rollout = rollout_controller(
                risk,
                tables,
                evaluation.labels,
                geo,
                float(threshold),
                "branch_local",
                base_threshold=base_threshold,
                decision_rule="risk_value",
                values=value,
            )
            metrics = rollout["metrics_per_parcel"]
            aucst_columns.append(metrics["aucst"] - reference["aucst"])
            wrong_columns.append(metrics["mean_wrong"] - reference["mean_wrong"])
            stable_columns.append(metrics["aucst"][stable] - reference["aucst"][stable])
            action_rate.append(float(rollout["action_rate"]))
        aucst = np.stack(aucst_columns, axis=1)
        wrong = np.stack(wrong_columns, axis=1)
        stable_aucst = np.stack(stable_columns, axis=1)
        aucst_band = simultaneous_group_bootstrap_bounds(
            aucst, evaluation.groups, replicates=args.replicates,
            seed=20261700 + seed,
        )
        wrong_band = simultaneous_group_bootstrap_bounds(
            wrong, evaluation.groups, replicates=args.replicates,
            seed=20261800 + seed,
        )
        stable_band = simultaneous_group_bootstrap_bounds(
            stable_aucst, evaluation.groups[stable], replicates=args.replicates,
            seed=20261900 + seed,
        )
        utility = aucst.mean(axis=0)
        risk_mean = wrong.mean(axis=0)
        pareto = pareto_mask(utility, risk_mean)
        rows = []
        for index, threshold in enumerate(RISK_THRESHOLDS):
            rows.append({
                "threshold": float(threshold),
                "is_frozen_selected": bool(np.isclose(threshold, selected_threshold)),
                "is_pareto": bool(pareto[index]),
                "aucst_delta": float(utility[index]),
                "aucst_simultaneous_band": [
                    float(np.asarray(aucst_band["lower"])[index]),
                    float(np.asarray(aucst_band["upper"])[index]),
                ],
                "mean_wrong_delta": float(risk_mean[index]),
                "mean_wrong_simultaneous_band": [
                    float(np.asarray(wrong_band["lower"])[index]),
                    float(np.asarray(wrong_band["upper"])[index]),
                ],
                "stable_aucst_delta": float(stable_aucst[:, index].mean()),
                "stable_aucst_simultaneous_band": [
                    float(np.asarray(stable_band["lower"])[index]),
                    float(np.asarray(stable_band["upper"])[index]),
                ],
                "action_rate": action_rate[index],
            })
        evaluations[str(seed)] = {
            "frontier": rows,
            "oracle_aucst_delta": float(np.mean(
                oracle.metrics_per_parcel["aucst"] - reference["aucst"]
            )),
            "effective_groups": int(len(np.unique(evaluation.groups.astype(str)))),
            "stable_effective_groups": int(len(np.unique(evaluation.groups[stable].astype(str)))),
            "provenance": evaluation.provenance,
        }
    payload = {
        "schema_version": 1,
        "experiment": "Frozen BESPA retrospective utility-risk frontier",
        "dataset": loader.dataset,
        "frozen_result": str(frozen_path),
        "frozen_result_sha256": sha256_file(frozen_path),
        "selected_threshold": selected_threshold,
        "base_threshold": base_threshold,
        "threshold_family": RISK_THRESHOLDS.tolist(),
        "retrospective_diagnostic_only": True,
        "changes_frozen_policy": False,
        "target_or_locked_holdout_read": False,
        "evaluations": evaluations,
        "provenance": {
            "audit_code_commit": _commit(),
            "audit_code_sha256": _code_sha256(),
            "frozen_controller_commit": frozen["provenance"]["code_commit"],
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({
        seed: [
            row for row in result["frontier"]
            if row["is_frozen_selected"] or np.isclose(row["threshold"], 0.2)
        ]
        for seed, result in evaluations.items()
    }, indent=2), flush=True)
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("catcrops", "nrw", "sandboxnl"))
    ap.add_argument("--frozen-result", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--oracle-batch-size", type=int, default=4096)
    ap.add_argument("--nrw-model-root")
    ap.add_argument("--nrw-packed")
    ap.add_argument("--nrw-tree")
    ap.add_argument("--nrw-gate")
    ap.add_argument("--sandbox-model-root")
    ap.add_argument("--sandbox-metadata")
    ap.add_argument("--sandbox-hcat")
    ap.add_argument("--sandbox-gate")
    ap.add_argument("--cat-model-root")
    ap.add_argument("--cat-tree")
    ap.add_argument("--cat-frozen")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
