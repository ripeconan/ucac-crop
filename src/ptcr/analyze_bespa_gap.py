#!/usr/bin/env python3
"""Decompose BESPA's unrecovered rich-oracle headroom.

This is a label-aware retrospective mechanism diagnostic.  It never changes
the frozen controller or its operating point.  Counterfactual rollouts replace
the learned risk head, the learned value head, or both with their exact
evaluation-label-derived counterparts and use a two-player Shapley
decomposition of the remaining rollout gap.
"""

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
    trajectory_metrics_per_parcel,
)
from .branch_local_prior_controller import (
    RiskCalibrator,
    branch_local_action_advantages,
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
        raise ValueError("PTCR_CODE_COMMIT must pin the mechanism-analysis commit")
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


def shapley_shortfall(
    learned_learned: np.ndarray,
    oracle_risk_learned_value: np.ndarray,
    learned_risk_oracle_value: np.ndarray,
    oracle_oracle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-parcel risk/value contributions to V11 - V00."""

    v00 = np.asarray(learned_learned, dtype=np.float64)
    v10 = np.asarray(oracle_risk_learned_value, dtype=np.float64)
    v01 = np.asarray(learned_risk_oracle_value, dtype=np.float64)
    v11 = np.asarray(oracle_oracle, dtype=np.float64)
    if not (v00.shape == v10.shape == v01.shape == v11.shape):
        raise ValueError("Shapley rollout arrays differ")
    risk = 0.5 * ((v10 - v00) + (v11 - v01))
    value = 0.5 * ((v01 - v00) + (v11 - v10))
    if not np.allclose(risk + value, v11 - v00, atol=1e-10):
        raise AssertionError("risk/value Shapley decomposition does not close")
    return risk, value


def _rollout(
    risk: np.ndarray,
    value: np.ndarray,
    tables: CandidateTables,
    labels: np.ndarray,
    geo: dict[str, np.ndarray],
    threshold: float,
    base_threshold: float,
) -> dict[str, np.ndarray]:
    result = rollout_controller(
        risk,
        tables,
        labels,
        geo,
        threshold,
        "branch_local",
        base_threshold=base_threshold,
        decision_rule="risk_value",
        values=value,
    )
    return result["metrics_per_parcel"]


def _summary(values: np.ndarray, groups: np.ndarray, seed: int, replicates: int) -> dict[str, Any]:
    return paired_group_bootstrap_ci(
        values, groups, replicates=replicates, seed=seed,
    )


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
        x_thresholds=np.asarray(frozen["risk_calibrator"]["x_thresholds"], dtype=np.float32),
        y_thresholds=np.asarray(frozen["risk_calibrator"]["y_thresholds"], dtype=np.float32),
    )
    threshold = float(frozen["threshold_selection"]["branch_local"]["chosen"]["threshold"])
    base_threshold = float(frozen["threshold_selection"]["defer_only"]["chosen"]["threshold"])
    geo = build_geometry(loader.hierarchy)
    evaluations: dict[str, Any] = {}

    for seed in SEEDS:
        print(f"mechanism decomposition seed={seed}", flush=True)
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
        dp_oracle = solved["branch_local_attenuation"]
        assert isinstance(tables, CandidateTables) and isinstance(dp_oracle, OracleResult)
        learned_risk, learned_value = score_true_path_states(
            state,
            evaluation.history,
            evaluation.current,
            tables,
            geo,
            device,
            return_values=True,
        )
        learned_risk = calibrate_finite_scores(learned_risk, calibrator)
        oracle_value = branch_local_action_advantages(tables)
        if oracle_value.shape != learned_risk.shape:
            raise AssertionError("oracle-value and learned-score tensors differ")
        oracle_risk = np.where(np.isfinite(oracle_value), 0.0, np.inf).astype(np.float32)

        variants = {
            "learned_risk_learned_value": _rollout(
                learned_risk, learned_value, tables, evaluation.labels, geo,
                threshold, base_threshold,
            ),
            "oracle_risk_learned_value": _rollout(
                oracle_risk, learned_value, tables, evaluation.labels, geo,
                threshold, base_threshold,
            ),
            "learned_risk_oracle_value": _rollout(
                learned_risk, oracle_value, tables, evaluation.labels, geo,
                threshold, base_threshold,
            ),
            "oracle_risk_oracle_value": _rollout(
                oracle_risk, oracle_value, tables, evaluation.labels, geo,
                threshold, base_threshold,
            ),
        }
        reference_trajectory = _monotone_project(tables.global_nodes[0], geo)
        reference = trajectory_metrics_per_parcel(
            reference_trajectory, evaluation.labels, geo,
        )
        delta = {
            name: metrics["aucst"].astype(float) - reference["aucst"].astype(float)
            for name, metrics in variants.items()
        }
        dp_delta = (
            dp_oracle.metrics_per_parcel["aucst"].astype(float)
            - reference["aucst"].astype(float)
        )
        risk_shortfall, value_shortfall = shapley_shortfall(
            delta["learned_risk_learned_value"],
            delta["oracle_risk_learned_value"],
            delta["learned_risk_oracle_value"],
            delta["oracle_risk_oracle_value"],
        )
        rollout_shortfall = dp_delta - delta["oracle_risk_oracle_value"]
        unrecovered = dp_delta - delta["learned_risk_learned_value"]
        if not np.allclose(
            risk_shortfall + value_shortfall + rollout_shortfall,
            unrecovered,
            atol=1e-7,
        ):
            raise AssertionError("full oracle-gap decomposition does not close")
        groups = evaluation.groups
        evaluations[str(seed)] = {
            "action_space_headroom": _summary(dp_delta, groups, 20260800 + seed, args.replicates),
            "actual_recovered_utility": _summary(
                delta["learned_risk_learned_value"], groups, 20260810 + seed, args.replicates,
            ),
            "counterfactual_utility": {
                name: _summary(values, groups, 20260820 + seed + index * 100, args.replicates)
                for index, (name, values) in enumerate(delta.items())
            },
            "unrecovered_headroom": _summary(unrecovered, groups, 20261300 + seed, args.replicates),
            "shortfall_decomposition": {
                "learned_risk_head": _summary(risk_shortfall, groups, 20261400 + seed, args.replicates),
                "learned_value_head": _summary(value_shortfall, groups, 20261500 + seed, args.replicates),
                "analytic_rollout_vs_dp": _summary(
                    rollout_shortfall, groups, 20261600 + seed, args.replicates,
                ),
            },
            "closure_error": float(np.max(np.abs(
                risk_shortfall + value_shortfall + rollout_shortfall - unrecovered
            ))),
            "oracle_recovery_fraction": float(
                delta["learned_risk_learned_value"].mean() / dp_delta.mean()
            ) if dp_delta.mean() > 1e-12 else 0.0,
            "effective_groups": int(len(np.unique(groups.astype(str)))),
            "provenance": evaluation.provenance,
        }

    payload = {
        "schema_version": 1,
        "experiment": "Frozen BESPA rich-oracle gap decomposition",
        "interpretation": {
            "label_aware_retrospective_diagnostic": True,
            "changes_frozen_policy": False,
            "risk_value_attribution": "two-player Shapley over learned/oracle head substitutions",
            "rollout_shortfall": "label-aware DP oracle minus oracle-risk+oracle-value analytic rollout",
        },
        "dataset": loader.dataset,
        "frozen_result": str(frozen_path),
        "frozen_result_sha256": sha256_file(frozen_path),
        "model_sha256": frozen["provenance"]["model_sha256"],
        "threshold": threshold,
        "base_threshold": base_threshold,
        "replicates": args.replicates,
        "evaluations": evaluations,
        "target_or_locked_holdout_read": False,
        "provenance": {
            "analysis_code_commit": _commit(),
            "analysis_code_sha256": _code_sha256(),
            "frozen_controller_commit": frozen["provenance"]["code_commit"],
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({
        seed: {
            "headroom": row["action_space_headroom"]["estimate"],
            "actual": row["actual_recovered_utility"]["estimate"],
            "shortfall": {
                key: value["estimate"]
                for key, value in row["shortfall_decomposition"].items()
            },
        }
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
