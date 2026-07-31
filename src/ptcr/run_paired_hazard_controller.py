#!/usr/bin/env python3
"""Run the same source-refit counterfactual hazard veto on paired posteriors.

This adapter is intentionally small.  It reuses the exact hazard target,
dual-stream features, matched-risk selection, and accept-or-hold rollout used
by the NRW controller, but accepts already exported current/history posterior
pairs.  Its first use is the retrospective Quinton 2019 -> 2020 unification
audit; no target row is used for fitting or operating-point selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actionability_probe import (
    FEATURE_NAMES,
    _monotone_project,
    build_geometry,
    fit_probe,
    predict_probe,
    trajectory_metrics_per_parcel,
)
from .confusion_tree import load_tree_artifact
from .evaluate_nrw_b0 import _oof_metrics, build_nrw_features
from .export_catcrops_hazard_logits import sha256_file
from .nrw_epistemic_hazard_veto import EPISTEMIC_FEATURE_NAMES, epistemic_features
from .nrw_hazard_veto import route_perfect_hold
from .nrw_matched_risk_baselines import evaluate_choices, score_frontier, select_family
from .nrw_stateful_veto import MATCHED_RISK_GRID
from .run_branch_local_prior_controller import _quinton_roles, _softmax32
from .strong_baselines_cache import hsc_independent_grid


SEEDS = (0, 7, 42)
FIT_ROLES = ("train", "evaluation")
CALIBRATION_ROLE = "selection"
PRIMARY_RISK = "0.06"
THETA_GRID = np.unique(
    np.concatenate(
        [
            np.linspace(0.01, 0.99, 99, dtype=np.float64),
            np.linspace(0.9901, 0.9999, 99, dtype=np.float64),
        ]
    )
)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _load_pair_root(
    root: Path, members: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    current_members: list[np.ndarray] = []
    history_members: list[np.ndarray] = []
    reference: dict[str, np.ndarray] | None = None
    provenance: list[dict[str, Any]] = []
    aligned_keys = ("labels", "previous_labels", "field_ids")
    for seed in members:
        current_path = root / f"seed{seed}_current.npz"
        history_path = root / f"seed{seed}_history.npz"
        current = _load_npz(current_path)
        history = _load_npz(history_path)
        for key in aligned_keys:
            if not np.array_equal(current[key], history[key]):
                raise ValueError(f"current/history mismatch for seed {seed}: {key}")
        if reference is None:
            reference = current
        else:
            for key in aligned_keys:
                if not np.array_equal(reference[key], current[key]):
                    raise ValueError(f"member caches are not aligned: seed={seed}, key={key}")
        current_members.append(_softmax32(current["logits"]))
        history_members.append(_softmax32(history["logits"]))
        provenance.extend(
            [
                {"kind": "current", "seed": seed, "path": str(current_path),
                 "sha256": sha256_file(current_path)},
                {"kind": "history", "seed": seed, "path": str(history_path),
                 "sha256": sha256_file(history_path)},
            ]
        )
    assert reference is not None
    return (
        np.stack(current_members),
        np.stack(history_members),
        reference,
        provenance,
    )


def _reference_frontier(
    posterior: np.ndarray,
    labels: np.ndarray,
    hierarchy: Any,
    geo: dict[str, np.ndarray],
    risk_limit: float = 0.08,
) -> dict[str, Any]:
    independent = hsc_independent_grid(hierarchy, posterior, THETA_GRID)
    frontier = []
    for index, theta in enumerate(THETA_GRID):
        trajectory = _monotone_project(independent[index], geo)
        per = trajectory_metrics_per_parcel(trajectory, labels, geo)
        frontier.append(
            {
                "theta": float(theta),
                **{key: float(value.mean()) for key, value in per.items()},
            }
        )
    feasible = [row for row in frontier if row["mean_wrong"] <= risk_limit + 1e-12]
    if not feasible:
        raise RuntimeError("no HSC threshold satisfies the frozen source risk limit")
    chosen = max(
        feasible,
        key=lambda row: (row["aucst"], -row["mean_wrong"], row["theta"]),
    )
    return {"chosen": chosen, "frontier": frontier, "risk_limit": risk_limit}


def _controller_features(
    current_members: np.ndarray,
    history_members: np.ndarray,
    previous_zero: np.ndarray,
    hierarchy: Any,
) -> np.ndarray:
    current = current_members.mean(axis=0)
    history = history_members.mean(axis=0)
    base = build_nrw_features(history, current, previous_zero + 1, hierarchy)
    epistemic = epistemic_features(current_members, history_members, previous_zero)
    return np.concatenate([base, epistemic], axis=-1).astype(np.float32)


def _fit_source(
    current_members: np.ndarray,
    history_members: np.ndarray,
    arrays: dict[str, np.ndarray],
    hierarchy: Any,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = arrays["labels"].astype(np.int64)
    previous = arrays["previous_labels"].astype(np.int64)
    field_ids = arrays["field_ids"].astype(str)
    roles = _quinton_roles(field_ids)
    fit = np.isin(roles, FIT_ROLES)
    calibration = roles == CALIBRATION_ROLE
    if not fit.any() or not calibration.any() or np.any(fit & calibration):
        raise AssertionError("fit and calibration roles must be non-empty and disjoint")
    current = current_members.mean(axis=0)
    history = history_members.mean(axis=0)
    geo = build_geometry(hierarchy)
    reference = _reference_frontier(
        history[calibration], labels[calibration], hierarchy, geo
    )
    anchor_theta = float(reference["chosen"]["theta"])
    independent = hsc_independent_grid(
        hierarchy, history, np.asarray([anchor_theta], dtype=np.float64)
    )[0]
    fit_targets = route_perfect_hold(independent[fit], labels[fit], geo)[1]
    calibration_targets = route_perfect_hold(
        independent[calibration], labels[calibration], geo
    )[1]
    features = _controller_features(
        current_members, history_members, previous, hierarchy
    )
    model, mean, scale = fit_probe(
        features[fit].reshape(-1, features.shape[-1]),
        fit_targets.reshape(-1).astype(np.float32),
        device,
    )
    calibration_scores = predict_probe(
        model,
        features[calibration].reshape(-1, features.shape[-1]),
        mean,
        scale,
        device,
    ).reshape((-1, features.shape[1]))
    calibration_reference = trajectory_metrics_per_parcel(
        _monotone_project(independent[calibration], geo),
        labels[calibration],
        geo,
    )
    veto_frontier = score_frontier(
        calibration_scores,
        independent[calibration],
        labels[calibration],
        previous[calibration],
        calibration_reference,
        geo,
    )
    choices = select_family(
        reference["frontier"], reference["chosen"], veto_frontier,
        "source_refit_dual_epistemic_hazard_veto",
    )
    model_state = {
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "mean": torch.from_numpy(mean),
        "scale": torch.from_numpy(scale),
    }
    summary = {
        "n_fit": int(fit.sum()),
        "n_calibration": int(calibration.sum()),
        "fit_roles": list(FIT_ROLES),
        "calibration_role": CALIBRATION_ROLE,
        "anchor_theta": anchor_theta,
        "hazard_prevalence_fit": float(fit_targets.mean()),
        "hazard_metrics_calibration": _oof_metrics(
            calibration_targets,
            np.ones_like(calibration_targets, dtype=bool),
            calibration_scores,
        ),
        "matched_risk_choices": choices,
        "role_hash": hashlib.sha256(roles.astype("U16").tobytes()).hexdigest(),
    }
    runtime = {
        "model": model,
        "mean": mean,
        "scale": scale,
        "hierarchy": hierarchy,
        "choices": choices,
    }
    return {"state": model_state, "summary": summary}, runtime


def _evaluate_target(
    runtime: dict[str, Any],
    current_members: np.ndarray,
    history_members: np.ndarray,
    arrays: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    hierarchy = runtime["hierarchy"]
    features = _controller_features(
        current_members,
        history_members,
        arrays["previous_labels"].astype(np.int64),
        hierarchy,
    )
    scores = predict_probe(
        runtime["model"],
        features.reshape(-1, features.shape[-1]),
        runtime["mean"],
        runtime["scale"],
        device,
    ).reshape(features.shape[:2])
    return evaluate_choices(
        runtime["choices"],
        scores,
        history_members.mean(axis=0),
        arrays["labels"].astype(np.int64),
        arrays["previous_labels"].astype(np.int64),
        arrays["field_ids"].astype(str),
        hierarchy,
        build_geometry(hierarchy),
    )


def _gate(result: dict[str, Any]) -> dict[str, Any]:
    primary = result[PRIMARY_RISK]
    stable = primary["target_strata"].get("previous_same", {"aucst_delta": 0.0})
    checks = {
        "aucst_delta_at_least_0p005": primary["target_aucst_delta"] >= 0.005,
        "paired_group_ci_lower_positive": (
            primary["target_aucst_block_bootstrap"]["ci95_low"] > 0.0
        ),
        "wrong_delta_at_most_0p002": primary["target_wrong_delta"] <= 0.002,
        "previous_same_aucst_at_least_minus_0p005": (
            stable["aucst_delta"] >= -0.005
        ),
        "nonzero_controller_selected": primary["source"] != "vanilla_hsc",
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite unified audit: {output}")
    members = tuple(int(value) for value in args.members.split(","))
    if not members or any(seed not in SEEDS for seed in members):
        raise ValueError(f"members must be a non-empty subset of {SEEDS}")
    source_current, source_history, source_arrays, source_provenance = _load_pair_root(
        Path(args.source_root), members
    )
    hierarchy, tree_metadata = load_tree_artifact(Path(args.tree))
    if hierarchy.n_classes != source_current.shape[-1]:
        raise ValueError("tree and posterior class counts differ")
    device = torch.device(args.device)
    trained, runtime = _fit_source(
        source_current, source_history, source_arrays, hierarchy, device
    )
    targets: dict[str, Any] = {}
    target_provenance: list[dict[str, Any]] = []
    target_contract: dict[str, Any] = {}
    if args.target_root:
        target_current, target_history, target_arrays, target_provenance = _load_pair_root(
            Path(args.target_root), members
        )
        overlap = np.intersect1d(
            source_arrays["field_ids"].astype(str),
            target_arrays["field_ids"].astype(str),
        )
        if len(overlap):
            raise ValueError(f"source/target field identity overlap: {len(overlap)}")
        target_contract = {
            "source_target_field_id_overlap": 0,
            "source_year": str(source_arrays.get("year", np.asarray("unknown")).item()),
            "target_year": str(target_arrays.get("year", np.asarray("unknown")).item()),
        }
        targets[args.target_name] = _evaluate_target(
            runtime, target_current, target_history, target_arrays, device
        )
    payload = {
        "schema_version": 1,
        "experiment": "paired-posterior source-refit counterfactual hazard controller",
        "scope": "RETROSPECTIVE_UNIFICATION_AUDIT_NOT_CLEAN_CONFIRMATION",
        "members": list(members),
        "feature_names": list(FEATURE_NAMES + EPISTEMIC_FEATURE_NAMES),
        "source": trained["summary"],
        "targets": targets,
        "primary_risk": float(PRIMARY_RISK),
        "gates": {name: _gate(result) for name, result in targets.items()},
        "provenance": {
            **target_contract,
            "target_used_for_fit_or_selection": False,
            "tree_path": str(Path(args.tree)),
            "tree_sha256": sha256_file(Path(args.tree)),
            "tree_metadata": tree_metadata,
            "source_caches": source_provenance,
            "target_caches": target_provenance,
            "code_sha256": sha256_file(Path(__file__)),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            **trained["state"],
            "feature_names": payload["feature_names"],
            "members": list(members),
            "matched_risk_choices": trained["summary"]["matched_risk_choices"],
        },
        output / "controller.pt",
    )
    (output / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--target-root", type=Path)
    ap.add_argument("--target-name", default="target")
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--members", default="0,7,42")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    result = run(parser().parse_args())
    print(
        json.dumps(
            {
                "scope": result["scope"],
                "members": result["members"],
                "primary_risk": result["primary_risk"],
                "gates": result["gates"],
                "primary": {
                    name: values[PRIMARY_RISK]
                    for name, values in result["targets"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
