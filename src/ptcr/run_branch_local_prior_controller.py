#!/usr/bin/env python3
"""Train and evaluate the frozen Stateful Branch-Local Prior Annealing gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .actionability_probe import (
    RISK_LIMIT,
    THETA_GRID,
    _average_precision,
    _monotone_project,
    build_geometry,
    trajectory_metrics_per_parcel,
)
from .action_certificates import apply_certificate, consensus_mask
from .branch_local_prior_controller import (
    FEATURE_NAMES,
    CandidateTables,
    branch_conditioned_evidence_sequences,
    build_risk_training_rows,
    calibrate_finite_scores,
    evaluate_frozen_controller,
    fit_evidence_risk_model,
    fit_isotonic_calibrator,
    group_folds,
    predict_evidence_risk_value,
    score_true_path_states,
    select_controller_threshold,
)
from .catcrops_hazard_replication import (
    history_posterior as cat_history_posterior,
)
from .catcrops_hazard_replication import (
    train_transition_prior as cat_train_transition_prior,
)
from .confusion_tree import (
    FlatLabelTree,
    build_confusion_tree,
    load_tree_artifact,
    tree_fingerprint,
)
from .evaluate_nrw_b0 import (
    build_official_hierarchy,
    history_posterior,
    train_transition_matrix,
)
from .evaluate_sandboxnl_smoke_actionability import build_hcat_smoke_hierarchy
from .export_catcrops_hazard_logits import sha256_file
from .probe_catcrops_cair import binary_auc
from .rich_action_oracle import OracleResult, solve_rich_action_oracles
from .strong_baselines_cache import hsc_independent_grid

SEEDS = (0, 7, 42)
CONTROLLER_SEED = 20260730


def _code_commit() -> str:
    value = os.environ.get("PTCR_CODE_COMMIT", "").strip().lower()
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError("PTCR_CODE_COMMIT must pin the full implementation commit")
    return value


def _code_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(__file__).with_name("action_certificates.py"),
        Path(__file__).with_name("branch_local_prior_controller.py"),
        Path(__file__).with_name("rich_action_oracle.py"),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SplitData:
    current: np.ndarray
    history: np.ndarray
    labels: np.ndarray
    previous_one_based: np.ndarray
    groups: np.ndarray
    theta: float
    history_lambda: float
    provenance: dict[str, Any]


@dataclass(frozen=True)
class DatasetLoader:
    dataset: str
    hierarchy: FlatLabelTree
    load_seed: Any
    provenance: dict[str, Any]
    evaluation_seeds: tuple[int, ...] = SEEDS


def _softmax32(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    values -= values.max(axis=-1, keepdims=True)
    np.exp(values, out=values)
    values /= values.sum(axis=-1, keepdims=True)
    return values


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        return {key: np.asarray(cache[key]) for key in cache.files}


def _quinton_roles(field_ids: np.ndarray) -> np.ndarray:
    buckets = []
    for field_id in np.asarray(field_ids).astype(str):
        digest = hashlib.sha256(f"quinton-fast-split-v1:{field_id}".encode()).digest()
        buckets.append(int.from_bytes(digest[:8], "little") % 10)
    buckets = np.asarray(buckets)
    return np.where(buckets < 6, "train", np.where(buckets < 8, "selection", "evaluation"))


def _select_quinton_theta(
    history: np.ndarray, labels: np.ndarray, hierarchy: FlatLabelTree
) -> dict[str, Any]:
    """Keep risk=0.08 while extending the numerical grid above 0.99."""
    geo = build_geometry(hierarchy)
    thresholds = np.unique(
        np.concatenate([THETA_GRID, np.linspace(0.9901, 0.9999, 99, dtype=np.float64)])
    )
    nodes = hsc_independent_grid(hierarchy, history, thresholds)
    frontier = []
    for index, theta in enumerate(thresholds):
        trajectory = _monotone_project(nodes[index], geo)
        per = trajectory_metrics_per_parcel(trajectory, labels, geo)
        frontier.append(
            {
                "theta": float(theta),
                "aucst": float(per["aucst"].mean()),
                "mean_wrong": float(per["mean_wrong"].mean()),
            }
        )
    feasible = [row for row in frontier if row["mean_wrong"] <= RISK_LIMIT + 1e-12]
    if not feasible:
        raise RuntimeError("Quinton has no reference theta satisfying risk=0.08")
    chosen = max(feasible, key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]))
    return {
        "chosen": chosen,
        "frontier": frontier,
        "risk_limit": RISK_LIMIT,
        "grid_extension": "0.9901..0.9999; safety limit unchanged",
    }


def _make_loader(args: argparse.Namespace) -> DatasetLoader:
    if args.dataset == "quinton":
        current_path = Path(args.quinton_current)
        history_path = Path(args.quinton_history)
        current_arrays = _load_npz(current_path)
        history_arrays = _load_npz(history_path)
        for key in ("field_ids", "labels", "previous_labels", "official_folds"):
            if not np.array_equal(current_arrays[key], history_arrays[key]):
                raise ValueError(f"Quinton current/history mismatch: {key}")
        labels = current_arrays["labels"].astype(np.int64)
        previous = current_arrays["previous_labels"].astype(np.int64)
        field_ids = current_arrays["field_ids"].astype(str)
        roles = _quinton_roles(field_ids)
        current = _softmax32(current_arrays["logits"])
        history = _softmax32(history_arrays["logits"])
        quinton_tree = getattr(args, "quinton_tree", None)
        if quinton_tree:
            hierarchy, quinton_tree_metadata = load_tree_artifact(Path(quinton_tree))
            if hierarchy.n_classes != current.shape[-1]:
                raise ValueError("frozen Quinton tree/classifier class counts differ")
        else:
            hierarchy = build_confusion_tree(
                current[roles == "train"], labels[roles == "train"], early_fraction=0.5
            )
            quinton_tree_metadata = None
        theta_result = _select_quinton_theta(
            history[roles == "selection"], labels[roles == "selection"], hierarchy
        )
        theta = float(theta_result["chosen"]["theta"])

        def load_seed(seed: int, role: str) -> SplitData:
            if seed != 0:
                raise ValueError("Quinton fast screen has one official OOF model set")
            mask = roles == role
            return SplitData(
                current=current[mask],
                history=history[mask],
                labels=labels[mask],
                previous_one_based=previous[mask] + 1,
                groups=field_ids[mask],
                theta=theta,
                history_lambda=1.0,
                provenance={
                    "current_logits": str(current_path),
                    "current_logits_sha256": sha256_file(current_path),
                    "history_logits": str(history_path),
                    "history_logits_sha256": sha256_file(history_path),
                    "role": role,
                    "n": int(mask.sum()),
                    "official_field_oof": True,
                    "official_backbone_seed_replicates": 1,
                },
            )

        return DatasetLoader(
            dataset="quinton_official_oof_development",
            hierarchy=hierarchy,
            load_seed=load_seed,
            provenance={
                "current_logits_sha256": sha256_file(current_path),
                "history_logits_sha256": sha256_file(history_path),
                "theta_selection": theta_result,
                "sample_mode": str(current_arrays.get("selection_mode", "unknown")),
                "tree_path": None if not quinton_tree else str(Path(quinton_tree)),
                "tree_sha256": None if not quinton_tree else sha256_file(Path(quinton_tree)),
                "tree_metadata": quinton_tree_metadata,
                "confirmation_claim": False,
            },
            evaluation_seeds=(0,),
        )

    if args.dataset == "nrw":
        packed = json.loads(Path(args.nrw_packed).read_text(encoding="utf-8"))
        official = json.loads(Path(args.nrw_tree).read_text(encoding="utf-8"))
        hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
        gate = json.loads(Path(args.nrw_gate).read_text(encoding="utf-8"))

        nrw_kind = str(getattr(args, "nrw_kind", "full"))
        nrw_sensor = str(getattr(args, "nrw_sensor", "s2s1"))
        if nrw_kind not in {"full", "core"} or nrw_sensor not in {"s2", "s2s1"}:
            raise ValueError("invalid NRW kind/sensor adapter")

        def load_seed(seed: int, role: str) -> SplitData:
            stem = f"nrw_b0_{nrw_kind}_{nrw_sensor}_seed{seed}"
            path = Path(args.nrw_model_root) / f"{stem}_prefix_logits.npz"
            arrays = _load_npz(path)
            roles = arrays["roles"].astype(str)
            mask = roles == role
            labels = arrays["labels"].astype(np.int64)
            previous = arrays["previous_labels"].astype(np.int64)
            transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
            current_all = _softmax32(arrays["logits"])
            frozen = gate["configurations"][f"{nrw_kind}_{nrw_sensor}_seed{seed}"]
            lam = float(frozen["lambda"]["lambda_star"])
            current = current_all[mask]
            history = history_posterior(current, previous[mask], transition, lam)
            return SplitData(
                current=current,
                history=history,
                labels=labels[mask],
                previous_one_based=previous[mask] + 1,
                groups=arrays["blocks"][mask].astype(str),
                theta=float(frozen["theta_oracle"]),
                history_lambda=lam,
                provenance={
                    "logits": str(path),
                    "logits_sha256": sha256_file(path),
                    "role": role,
                    "n": int(mask.sum()),
                },
            )

        provenance = {
            "packed_sha256": packed["packed_sha256"],
            "tree_sha256": sha256_file(args.nrw_tree),
            "gate_sha256": sha256_file(args.nrw_gate),
            "locked_2023_2024_read": False,
            "nrw_kind": nrw_kind,
            "nrw_sensor": nrw_sensor,
        }
        return DatasetLoader(
            f"nrw_{nrw_kind}_{nrw_sensor}", hierarchy, load_seed, provenance
        )

    if args.dataset == "sandboxnl":
        metadata = json.loads(Path(args.sandbox_metadata).read_text(encoding="utf-8"))
        catalog = pd.read_csv(args.sandbox_hcat, dtype=str)
        hierarchy = build_hcat_smoke_hierarchy(
            metadata["hcat4_codes"], catalog["hcat4_code"].tolist()
        )
        gate = json.loads(Path(args.sandbox_gate).read_text(encoding="utf-8"))

        def load_seed(seed: int, role: str) -> SplitData:
            path = Path(args.sandbox_model_root) / (
                f"sandboxnl_11prov_s1_seed{seed}_prefix_logits.npz"
            )
            arrays = _load_npz(path)
            roles = arrays["roles"].astype(str)
            mask = roles == role
            labels = arrays["labels"].astype(np.int64)
            previous = arrays["previous_labels"].astype(np.int64)
            transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
            current_all = _softmax32(arrays["logits"])
            frozen = gate["seeds"][str(seed)]
            lam = float(frozen["lambda"]["lambda_star"])
            current = current_all[mask]
            history = history_posterior(current, previous[mask], transition, lam)
            return SplitData(
                current=current,
                history=history,
                labels=labels[mask],
                previous_one_based=previous[mask] + 1,
                groups=arrays["blocks"][mask].astype(str),
                theta=float(frozen["theta_oracle"]),
                history_lambda=lam,
                provenance={
                    "logits": str(path),
                    "logits_sha256": sha256_file(path),
                    "role": role,
                    "n": int(mask.sum()),
                },
            )

        provenance = {
            "metadata_sha256": sha256_file(args.sandbox_metadata),
            "hcat_sha256": sha256_file(args.sandbox_hcat),
            "gate_sha256": sha256_file(args.sandbox_gate),
            "flevoland_excluded": True,
            "confirmation_data_read": False,
        }
        return DatasetLoader("sandboxnl_11prov_s1", hierarchy, load_seed, provenance)

    hierarchy, tree_metadata = load_tree_artifact(Path(args.cat_tree))
    frozen_all = json.loads(Path(args.cat_frozen).read_text(encoding="utf-8"))

    def load_seed(seed: int, role: str) -> SplitData:
        path = Path(args.cat_model_root) / f"source_seed{seed}" / "prefix_logits.npz"
        arrays = _load_npz(path)
        roles = arrays["roles"].astype(str)
        mask = roles == role
        labels = arrays["labels"].astype(np.int64)
        previous = arrays["previous_class"].astype(np.int64)
        transition = cat_train_transition_prior(previous, labels, roles, hierarchy.n_classes)
        current_all = _softmax32(arrays["logits"])
        frozen = frozen_all["ensembles"][f"seed{seed}"]
        lam = float(frozen["lambda"]["lambda_star"])
        current = current_all[mask]
        history = cat_history_posterior(current, previous[mask], transition, lam)
        return SplitData(
            current=current,
            history=history,
            labels=labels[mask],
            previous_one_based=previous[mask],
            groups=arrays["parcel_ids"][mask].astype(str),
            theta=float(frozen["anchor_theta"]),
            history_lambda=lam,
            provenance={
                "logits": str(path),
                "logits_sha256": sha256_file(path),
                "role": role,
                "n": int(mask.sum()),
            },
        )

    provenance = {
        "tree_sha256": sha256_file(args.cat_tree),
        "tree_metadata": tree_metadata,
        "source_frozen_sha256": sha256_file(args.cat_frozen),
        "target_2023_read": False,
    }
    return DatasetLoader("catcrops_source2022", hierarchy, load_seed, provenance)


def _slice_tables(tables: CandidateTables, mask: np.ndarray) -> CandidateTables:
    return CandidateTables(
        alphas=tables.alphas,
        path_nodes=tables.path_nodes[mask],
        path_information=tables.path_information[mask],
        path_lengths=tables.path_lengths[mask],
        global_nodes=tables.global_nodes[:, mask],
        global_positions=tables.global_positions[:, mask],
        branch_nodes=tables.branch_nodes[:, mask],
        branch_positions=tables.branch_positions[:, mask],
    )


def _risk_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, float]:
    y = np.asarray(target, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {"auroc": 0.0, "auprc": 0.0, "prevalence": float(y.mean())}
    return {
        "auroc": float(binary_auc(y, s)),
        "auprc": float(_average_precision(y, s)),
        "prevalence": float(y.mean()),
    }


def _value_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(target) & np.isfinite(prediction)
    if not mask.any():
        return {"rows": 0, "mae": 0.0, "correlation": 0.0}
    y = np.asarray(target[mask], dtype=np.float64)
    p = np.asarray(prediction[mask], dtype=np.float64)
    correlation = float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else 0.0
    return {
        "rows": int(mask.sum()),
        "mae": float(np.mean(np.abs(y - p))),
        "correlation": correlation,
        "positive_prediction_rate": float(np.mean(p > 0)),
    }


def _save_model(path: Path, state: Any, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu() for key, value in state.model.state_dict().items()
            },
            "mean": torch.from_numpy(state.mean),
            "scale": torch.from_numpy(state.scale),
            "feature_names": FEATURE_NAMES,
            "metadata": metadata,
        },
        temporary,
    )
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    loader = _make_loader(args)
    selection_seed = int(getattr(args, "selection_seed", 0))
    requested_evaluation_seeds = getattr(args, "evaluation_seeds", None)
    evaluation_seeds = (
        tuple(int(seed) for seed in requested_evaluation_seeds)
        if requested_evaluation_seeds
        else loader.evaluation_seeds
    )
    if not evaluation_seeds:
        raise ValueError("at least one evaluation seed is required")
    print(
        f"load selection seed={selection_seed} dataset={loader.dataset} "
        f"evaluation_seeds={evaluation_seeds}",
        flush=True,
    )
    selection = loader.load_seed(selection_seed, "selection")
    solved_selection = solve_rich_action_oracles(
        selection.history,
        selection.current,
        selection.labels,
        loader.hierarchy,
        selection.theta,
        batch_size=args.oracle_batch_size,
    )
    tables = solved_selection["candidate_tables"]
    oracle = solved_selection["branch_local_attenuation"]
    assert isinstance(tables, CandidateTables) and isinstance(oracle, OracleResult)
    geo = build_geometry(loader.hierarchy)
    training = build_risk_training_rows(
        selection.history,
        selection.current,
        selection.labels,
        selection.groups,
        tables,
        oracle,
        geo,
        state_coverage="reachable_true_path",
    )
    selection_evidence = branch_conditioned_evidence_sequences(
        selection.history, selection.current, tables, geo
    )
    print(json.dumps(training.summary, sort_keys=True), flush=True)
    sample_folds = group_folds(selection.groups)
    oof_candidate = np.full(len(training.unsafe), np.nan, dtype=np.float32)
    oof_candidate_value = np.full(len(training.unsafe), np.nan, dtype=np.float32)
    score_shape = (
        len(selection.labels),
        selection.current.shape[1],
        tables.path_nodes.shape[1],
        2 * len(tables.alphas),
    )
    oof_scores = np.full(score_shape, np.inf, dtype=np.float32)
    oof_values = np.full(score_shape, np.nan, dtype=np.float32)
    fold_models = []
    for fold in range(5):
        train_rows = training.folds != fold
        valid_rows = training.folds == fold
        print(
            f"fit fold={fold} train_rows={int(train_rows.sum())} "
            f"valid_rows={int(valid_rows.sum())}",
            flush=True,
        )
        state = fit_evidence_risk_model(
            features=training.features[train_rows],
            unsafe=training.unsafe[train_rows],
            sequences=selection_evidence,
            sample_indices=training.sample_indices[train_rows],
            cutoffs=training.cutoffs[train_rows],
            device=device,
            advantage=training.advantage[train_rows],
            held_positions=training.held_positions[train_rows],
            epochs=args.epochs,
            batch_size=args.train_batch_size,
            seed=CONTROLLER_SEED + fold,
        )
        fold_risk, fold_value = predict_evidence_risk_value(
            state,
            training.features[valid_rows],
            selection_evidence,
            training.sample_indices[valid_rows],
            training.cutoffs[valid_rows],
            device,
            held_positions=training.held_positions[valid_rows],
        )
        oof_candidate[valid_rows] = fold_risk
        oof_candidate_value[valid_rows] = fold_value
        sample_mask = sample_folds == fold
        subset_tables = _slice_tables(tables, sample_mask)
        fold_scores, fold_values = score_true_path_states(
            state,
            selection.history[sample_mask],
            selection.current[sample_mask],
            subset_tables,
            geo,
            device,
            return_values=True,
        )
        oof_scores[sample_mask] = fold_scores
        oof_values[sample_mask] = fold_values
        fold_models.append(state.summary)
        del state
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not np.isfinite(oof_candidate).all():
        raise AssertionError("OOF candidate scores are incomplete")
    if not np.isfinite(oof_candidate_value).all():
        raise AssertionError("OOF candidate values are incomplete")
    calibrator = fit_isotonic_calibrator(oof_candidate, training.unsafe)
    oof_candidate_calibrated = calibrator.transform(oof_candidate)
    oof_scores = calibrate_finite_scores(oof_scores, calibrator)
    persistence = int(getattr(args, "action_persistence", 0))
    if persistence < 0:
        raise ValueError("action persistence must be non-negative")
    selection_allowed_fraction = 1.0
    if persistence > 0:
        selection_allowed = consensus_mask(
            tables,
            geo,
            np.asarray(loader.hierarchy.parent, dtype=np.int64),
            persistence,
        )
        selection_allowed_fraction = float(selection_allowed[..., 1:].mean())
        oof_scores, oof_values = apply_certificate(
            oof_scores, oof_values, selection_allowed
        )
    selection_groups = (
        selection.groups
        if str(getattr(args, "selection_certification", "simultaneous"))
        == "simultaneous"
        else None
    )
    threshold_results = {}
    threshold_results["defer_only"] = select_controller_threshold(
        oof_scores,
        tables,
        selection.labels,
        selection.previous_one_based,
        geo,
        "defer_only",
        decision_rule="deepest",
        groups=selection_groups,
    )
    base_threshold = float(threshold_results["defer_only"]["chosen"]["threshold"])
    for family in ("global", "branch_local"):
        threshold_results[family] = select_controller_threshold(
            oof_scores,
            tables,
            selection.labels,
            selection.previous_one_based,
            geo,
            family,
            base_threshold=base_threshold,
            decision_rule="risk_value",
            values=oof_values,
            groups=selection_groups,
        )
    print(
        "frozen thresholds",
        {family: row["chosen"] for family, row in threshold_results.items()},
        flush=True,
    )

    print("fit full selection controller", flush=True)
    full_state = fit_evidence_risk_model(
        features=training.features,
        unsafe=training.unsafe,
        sequences=selection_evidence,
        sample_indices=training.sample_indices,
        cutoffs=training.cutoffs,
        device=device,
        advantage=training.advantage,
        held_positions=training.held_positions,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        seed=CONTROLLER_SEED,
    )
    model_path = Path(args.output).with_suffix(".pt")
    _save_model(
        model_path,
        full_state,
        {
            "dataset": loader.dataset,
            "selection_seed": selection_seed,
            "thresholds": {
                family: result["chosen"]["threshold"]
                for family, result in threshold_results.items()
            },
            "calibrator_x": calibrator.x_thresholds,
            "calibrator_y": calibrator.y_thresholds,
            "target_or_locked_holdout_read": False,
            "model_summary": full_state.summary,
            "action_persistence": persistence,
            "selection_certification": str(args.selection_certification),
        },
    )

    evaluations = {}
    for seed in evaluation_seeds:
        print(f"evaluate seed={seed}", flush=True)
        evaluation = loader.load_seed(seed, "evaluation")
        solved = solve_rich_action_oracles(
            evaluation.history,
            evaluation.current,
            evaluation.labels,
            loader.hierarchy,
            evaluation.theta,
            batch_size=args.oracle_batch_size,
        )
        eval_tables = solved["candidate_tables"]
        eval_oracle = solved["branch_local_attenuation"]
        assert isinstance(eval_tables, CandidateTables) and isinstance(eval_oracle, OracleResult)
        scores, values = score_true_path_states(
            full_state,
            evaluation.history,
            evaluation.current,
            eval_tables,
            geo,
            device,
            return_values=True,
        )
        scores = calibrate_finite_scores(scores, calibrator)
        evaluation_allowed_fraction = 1.0
        if persistence > 0:
            evaluation_allowed = consensus_mask(
                eval_tables,
                geo,
                np.asarray(loader.hierarchy.parent, dtype=np.int64),
                persistence,
            )
            evaluation_allowed_fraction = float(
                evaluation_allowed[..., 1:].mean()
            )
            scores, values = apply_certificate(scores, values, evaluation_allowed)
        family_results = {}
        for family in ("defer_only", "global", "branch_local"):
            threshold = float(threshold_results[family]["chosen"]["threshold"])
            family_results[family] = evaluate_frozen_controller(
                scores,
                eval_tables,
                evaluation.labels,
                evaluation.previous_one_based,
                geo,
                threshold,
                family,
                eval_oracle,
                base_threshold=(
                    None
                    if family == "defer_only"
                    else float(threshold_results["defer_only"]["chosen"]["threshold"])
                ),
                decision_rule=("deepest" if family == "defer_only" else "risk_value"),
                values=(None if family == "defer_only" else values),
            )
        main = family_results["branch_local"]
        defer = family_results["defer_only"]
        global_result = family_results["global"]
        gain = float(main["deltas"]["aucst_delta"])
        beyond_defer = gain - float(defer["deltas"]["aucst_delta"])
        beyond_global = gain - float(global_result["deltas"]["aucst_delta"])
        gates = {
            "L1_utility": gain >= 0.005,
            "L2_recovery": float(main["oracle_recovery_fraction"]) >= 0.25,
            "L3_safety": (
                float(main["deltas"]["mean_wrong_delta"]) <= 0.002
                and float(main["deltas"]["stable_aucst_delta"]) >= -0.005
            ),
            "L4_nontriviality": beyond_defer >= 0.002 and beyond_global > 0,
        }
        evaluations[str(seed)] = {
            "seed": seed,
            "families": family_results,
            "branch_beyond_defer_aucst": beyond_defer,
            "branch_beyond_global_aucst": beyond_global,
            "gates": gates,
            "passes_L1_L4": all(gates.values()),
            "provenance": evaluation.provenance,
            "certificate_allowed_fraction": evaluation_allowed_fraction,
        }
        print(
            f"seed={seed} gain={gain:+.6f} recovery={main['oracle_recovery_fraction']:.3f} "
            f"beyond_defer={beyond_defer:+.6f} beyond_global={beyond_global:+.6f} "
            f"pass={all(gates.values())}",
            flush=True,
        )
        del scores, solved
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gains = [
        evaluations[str(seed)]["families"]["branch_local"]["deltas"]["aucst_delta"]
        for seed in evaluation_seeds
    ]
    pass_count = sum(evaluations[str(seed)]["passes_L1_L4"] for seed in evaluation_seeds)
    stability_assessed = len(evaluation_seeds) >= 3
    l5 = stability_assessed and all(value > 0 for value in gains) and pass_count >= 2
    if stability_assessed:
        verdict = "BESPA_DATASET_PASS" if l5 else "BESPA_DATASET_FAIL"
    else:
        verdict = (
            "BESPA_DEVELOPMENT_SINGLE_MODEL_PASS"
            if pass_count == 1
            else "BESPA_DEVELOPMENT_SINGLE_MODEL_FAIL"
        )
    payload = {
        "schema_version": 1,
        "experiment": "BESPA risk-constrained DP action-value distillation gate",
        "dataset": loader.dataset,
        "selection_seed": selection_seed,
        "candidate_risk_oof": _risk_metrics(training.unsafe, oof_candidate),
        "candidate_risk_oof_calibrated": _risk_metrics(training.unsafe, oof_candidate_calibrated),
        "action_value_oof": _value_metrics(training.advantage, oof_candidate_value),
        "risk_calibrator": {
            "kind": "isotonic_oof_selection_only",
            "x_thresholds": calibrator.x_thresholds.tolist(),
            "y_thresholds": calibrator.y_thresholds.tolist(),
        },
        "training_rows": training.summary,
        "fold_models": fold_models,
        "full_model": full_state.summary,
        "threshold_selection": threshold_results,
        "action_certificate": {
            "kind": (
                "history_current_endpoint_same_immediate_child"
                if persistence > 0 else "none"
            ),
            "persistence_cutoffs": persistence,
            "selection_allowed_fraction": selection_allowed_fraction,
        },
        "selection_certification": str(args.selection_certification),
        "evaluations": evaluations,
        "dataset_gate": {
            "L5_stability": l5,
            "L5_stability_assessed": stability_assessed,
            "positive_aucst_all_evaluation_models": all(value > 0 for value in gains),
            "positive_aucst_3_of_3": (
                stability_assessed and all(value > 0 for value in gains)
            ),
            "passes_L1_L4_count": int(pass_count),
            "evaluation_model_count": len(evaluation_seeds),
            "verdict": verdict,
        },
        "feature_names": FEATURE_NAMES,
        "provenance": {
            **loader.provenance,
            "code_commit": _code_commit(),
            "code_sha256": _code_sha256(),
            "hierarchy_fingerprint": tree_fingerprint(loader.hierarchy),
            "selection": selection.provenance,
            "model_path": str(model_path),
            "model_sha256": sha256_file(model_path),
            "target_or_locked_holdout_read": False,
            "controller_seed": CONTROLLER_SEED,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(payload["dataset_gate"], indent=2, sort_keys=True), flush=True)
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        choices=("catcrops", "nrw", "sandboxnl", "quinton"),
    )
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-batch-size", type=int, default=8192)
    ap.add_argument("--oracle-batch-size", type=int, default=4096)
    ap.add_argument(
        "--selection-seed",
        type=int,
        default=0,
        help="posterior member used for controller fitting and threshold selection",
    )
    ap.add_argument(
        "--evaluation-seeds",
        type=int,
        nargs="+",
        help=(
            "posterior members evaluated by this controller; defaults to the "
            "dataset loader's historical evaluation set"
        ),
    )
    ap.add_argument("--nrw-model-root")
    ap.add_argument("--nrw-packed")
    ap.add_argument("--nrw-tree")
    ap.add_argument("--nrw-gate")
    ap.add_argument("--nrw-kind", choices=("full", "core"), default="full")
    ap.add_argument("--nrw-sensor", choices=("s2", "s2s1"), default="s2s1")
    ap.add_argument("--sandbox-model-root")
    ap.add_argument("--sandbox-metadata")
    ap.add_argument("--sandbox-hcat")
    ap.add_argument("--sandbox-gate")
    ap.add_argument("--cat-model-root")
    ap.add_argument("--cat-tree")
    ap.add_argument("--cat-frozen")
    ap.add_argument("--quinton-current")
    ap.add_argument("--quinton-history")
    ap.add_argument("--quinton-tree")
    ap.add_argument(
        "--action-persistence",
        type=int,
        default=0,
        help="endpoint-consensus persistence; zero preserves the historical runner",
    )
    ap.add_argument(
        "--selection-certification",
        choices=("point", "simultaneous"),
        default="simultaneous",
        help="point guardrails match the original positive protocols; simultaneous is stricter",
    )
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
