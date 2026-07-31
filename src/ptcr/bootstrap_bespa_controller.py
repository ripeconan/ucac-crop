#!/usr/bin/env python3
"""Paired group-bootstrap audit for a frozen BESPA controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import _monotone_project, build_geometry, trajectory_metrics_per_parcel
from .branch_local_prior_controller import (
    RiskCalibrator,
    calibrate_finite_scores,
    load_evidence_model,
    paired_group_bootstrap_ci,
    rollout_controller,
    score_true_path_states,
)
from .export_catcrops_hazard_logits import sha256_file
from .rich_action_oracle import CandidateTables, OracleResult, solve_rich_action_oracles
from .run_branch_local_prior_controller import SEEDS, _make_loader


def _commit() -> str:
    value = os.environ.get("PTCR_CODE_COMMIT", "").strip().lower()
    if len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError("PTCR_CODE_COMMIT must pin the full audit commit")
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
    if frozen["dataset"] != loader.dataset:
        raise ValueError("frozen result and requested dataset differ")
    model_path = Path(frozen["provenance"]["model_path"])
    if sha256_file(model_path) != frozen["provenance"]["model_sha256"]:
        raise ValueError("frozen model hash drifted")
    state = load_evidence_model(model_path, device)
    calibrator = RiskCalibrator(
        x_thresholds=np.asarray(
            frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32
        ),
        y_thresholds=np.asarray(
            frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32
        ),
    )
    thresholds = {
        family: float(row["chosen"]["threshold"])
        for family, row in frozen["threshold_selection"].items()
    }
    geo = build_geometry(loader.hierarchy)
    evaluations: dict[str, Any] = {}
    for seed in SEEDS:
        print(f"bootstrap evaluate seed={seed}", flush=True)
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
        rollouts = {}
        for family in ("defer_only", "global", "branch_local"):
            rollouts[family] = rollout_controller(
                risk,
                tables,
                evaluation.labels,
                geo,
                thresholds[family],
                family,
                base_threshold=(
                    None if family == "defer_only" else thresholds["defer_only"]
                ),
                decision_rule=(
                    "deepest" if family == "defer_only" else "risk_value"
                ),
                values=(None if family == "defer_only" else value),
            )
        reference_trajectory = _monotone_project(tables.global_nodes[0], geo)
        reference = trajectory_metrics_per_parcel(
            reference_trajectory, evaluation.labels, geo
        )
        metrics = {
            family: rollout["metrics_per_parcel"]
            for family, rollout in rollouts.items()
        }
        main = metrics["branch_local"]
        comparisons = {
            "vs_history": {
                key: paired_group_bootstrap_ci(
                    main[key] - reference[key],
                    evaluation.groups,
                    replicates=args.replicates,
                    seed=20260730 + seed,
                )
                for key in ("aucst", "mean_wrong", "early_aucst", "early_wrong")
            },
            "vs_defer": {
                "aucst": paired_group_bootstrap_ci(
                    main["aucst"] - metrics["defer_only"]["aucst"],
                    evaluation.groups,
                    replicates=args.replicates,
                    seed=20260740 + seed,
                )
            },
            "vs_global": {
                "aucst": paired_group_bootstrap_ci(
                    main["aucst"] - metrics["global"]["aucst"],
                    evaluation.groups,
                    replicates=args.replicates,
                    seed=20260750 + seed,
                )
            },
        }
        oracle_delta = float(
            np.mean(oracle.metrics_per_parcel["aucst"] - reference["aucst"])
        )
        main_delta = comparisons["vs_history"]["aucst"]["estimate"]
        evaluations[str(seed)] = {
            "comparisons": comparisons,
            "oracle_aucst_delta": oracle_delta,
            "oracle_recovery_fraction": (
                float(main_delta / oracle_delta) if oracle_delta > 1e-12 else 0.0
            ),
            "groups": {
                "count": int(len(np.unique(evaluation.groups.astype(str)))),
                "unit": "parcel" if loader.dataset.startswith("catcrops") else "spatial_block",
            },
            "provenance": evaluation.provenance,
        }
    payload = {
        "schema_version": 1,
        "experiment": "Frozen BESPA paired group-bootstrap audit",
        "dataset": loader.dataset,
        "frozen_result": str(frozen_path),
        "frozen_result_sha256": sha256_file(frozen_path),
        "model_sha256": frozen["provenance"]["model_sha256"],
        "replicates": args.replicates,
        "evaluations": evaluations,
        "target_or_locked_holdout_read": False,
        "provenance": {
            "audit_code_commit": _commit(),
            "audit_code_sha256": _code_sha256(),
            "frozen_controller_commit": frozen["provenance"]["code_commit"],
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    print(json.dumps({
        seed: row["comparisons"]["vs_history"]["aucst"]
        for seed, row in evaluations.items()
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
