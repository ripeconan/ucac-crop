#!/usr/bin/env python3
"""Run the frozen rich-action upper-bound audit on existing posterior caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .catcrops_hazard_replication import (
    history_posterior as cat_history_posterior,
    train_transition_prior as cat_train_transition_prior,
)
from .confusion_tree import FlatLabelTree, load_tree_artifact, tree_fingerprint
from .evaluate_nrw_b0 import (
    build_official_hierarchy,
    history_posterior,
    train_transition_matrix,
)
from .evaluate_sandboxnl_smoke_actionability import build_hcat_smoke_hierarchy
from .export_catcrops_hazard_logits import sha256_file
from .rich_action_oracle import ALPHA_GRID, OracleResult, solve_rich_action_oracles


SEEDS = (0, 7, 42)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260730


@dataclass(frozen=True)
class AuditCase:
    dataset: str
    seed: int
    current: np.ndarray
    history: np.ndarray
    labels: np.ndarray
    hierarchy: FlatLabelTree
    theta: float
    history_lambda: float
    clusters: np.ndarray
    cluster_kind: str
    provenance: dict[str, Any]


def _softmax32(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    values -= values.max(axis=-1, keepdims=True)
    np.exp(values, out=values)
    values /= values.sum(axis=-1, keepdims=True)
    return values


def _git_commit() -> str:
    frozen = os.environ.get("PTCR_CODE_COMMIT", "").strip()
    if frozen:
        if len(frozen) != 40 or any(ch not in "0123456789abcdef" for ch in frozen.lower()):
            raise ValueError("PTCR_CODE_COMMIT must be a full hexadecimal commit")
        return frozen.lower()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"


def _code_sha256() -> str:
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name("rich_action_oracle.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        return {key: np.asarray(cache[key]) for key in cache.files}


def _nrw_cases(args: argparse.Namespace) -> Iterator[AuditCase]:
    packed = json.loads(Path(args.nrw_packed).read_text(encoding="utf-8"))
    official = json.loads(Path(args.nrw_tree).read_text(encoding="utf-8"))
    hierarchy = build_official_hierarchy(packed["class_map"]["tokens"], official)
    gate = json.loads(Path(args.nrw_gate).read_text(encoding="utf-8"))
    for seed in SEEDS:
        path = Path(args.nrw_model_root) / f"nrw_b0_full_s2s1_seed{seed}_prefix_logits.npz"
        arrays = _load_npz(path)
        labels = arrays["labels"].astype(np.int64)
        previous = arrays["previous_labels"].astype(np.int64)
        roles = arrays["roles"].astype(str)
        evaluation = roles == "evaluation"
        current_all = _softmax32(arrays["logits"])
        transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
        frozen = gate["configurations"][f"full_s2s1_seed{seed}"]
        lam = float(frozen["lambda"]["lambda_star"])
        current = current_all[evaluation]
        history = history_posterior(
            current, previous[evaluation], transition, lam
        )
        del current_all
        yield AuditCase(
            dataset="nrw_full_s2s1",
            seed=seed,
            current=current,
            history=history,
            labels=labels[evaluation],
            hierarchy=hierarchy,
            theta=float(frozen["theta_oracle"]),
            history_lambda=lam,
            clusters=arrays["blocks"][evaluation].astype(str),
            cluster_kind="spatial_block",
            provenance={
                "logits": str(path),
                "logits_sha256": sha256_file(path),
                "packed_sha256": packed["packed_sha256"],
                "tree_sha256": sha256_file(args.nrw_tree),
                "gate_sha256": sha256_file(args.nrw_gate),
                "evaluation_rows": int(evaluation.sum()),
                "locked_2023_2024_read": False,
            },
        )


def _sandbox_cases(args: argparse.Namespace) -> Iterator[AuditCase]:
    metadata = json.loads(Path(args.sandbox_metadata).read_text(encoding="utf-8"))
    catalog = pd.read_csv(args.sandbox_hcat, dtype=str)
    hierarchy = build_hcat_smoke_hierarchy(
        metadata["hcat4_codes"], catalog["hcat4_code"].tolist()
    )
    gate = json.loads(Path(args.sandbox_gate).read_text(encoding="utf-8"))
    for seed in SEEDS:
        path = Path(args.sandbox_model_root) / (
            f"sandboxnl_11prov_s1_seed{seed}_prefix_logits.npz"
        )
        arrays = _load_npz(path)
        labels = arrays["labels"].astype(np.int64)
        previous = arrays["previous_labels"].astype(np.int64)
        roles = arrays["roles"].astype(str)
        evaluation = roles == "evaluation"
        current_all = _softmax32(arrays["logits"])
        transition = train_transition_matrix(previous, labels, roles, hierarchy.n_classes)
        frozen = gate["seeds"][str(seed)]
        lam = float(frozen["lambda"]["lambda_star"])
        current = current_all[evaluation]
        history = history_posterior(
            current, previous[evaluation], transition, lam
        )
        del current_all
        yield AuditCase(
            dataset="sandboxnl_11prov_s1",
            seed=seed,
            current=current,
            history=history,
            labels=labels[evaluation],
            hierarchy=hierarchy,
            theta=float(frozen["theta_oracle"]),
            history_lambda=lam,
            clusters=arrays["blocks"][evaluation].astype(str),
            cluster_kind="spatial_block",
            provenance={
                "logits": str(path),
                "logits_sha256": sha256_file(path),
                "metadata_sha256": sha256_file(args.sandbox_metadata),
                "hcat_sha256": sha256_file(args.sandbox_hcat),
                "gate_sha256": sha256_file(args.sandbox_gate),
                "evaluation_rows": int(evaluation.sum()),
                "flevoland_excluded": True,
                "confirmation_data_read": False,
            },
        )


def _catcrops_cases(args: argparse.Namespace) -> Iterator[AuditCase]:
    hierarchy, tree_metadata = load_tree_artifact(Path(args.cat_tree))
    frozen_all = json.loads(Path(args.cat_frozen).read_text(encoding="utf-8"))
    for seed in SEEDS:
        path = Path(args.cat_model_root) / f"source_seed{seed}" / "prefix_logits.npz"
        arrays = _load_npz(path)
        labels = arrays["labels"].astype(np.int64)
        previous = arrays["previous_class"].astype(np.int64)
        roles = arrays["roles"].astype(str)
        evaluation = roles == "evaluation"
        current_all = _softmax32(arrays["logits"])
        transition = cat_train_transition_prior(
            previous, labels, roles, hierarchy.n_classes
        )
        frozen = frozen_all["ensembles"][f"seed{seed}"]
        lam = float(frozen["lambda"]["lambda_star"])
        current = current_all[evaluation]
        history = cat_history_posterior(
            current, previous[evaluation], transition, lam
        )
        del current_all
        yield AuditCase(
            dataset="catcrops_source2022",
            seed=seed,
            current=current,
            history=history,
            labels=labels[evaluation],
            hierarchy=hierarchy,
            theta=float(frozen["anchor_theta"]),
            history_lambda=lam,
            clusters=arrays["parcel_ids"][evaluation].astype(str),
            cluster_kind="parcel_sensitivity",
            provenance={
                "logits": str(path),
                "logits_sha256": sha256_file(path),
                "tree_sha256": sha256_file(args.cat_tree),
                "tree_metadata": tree_metadata,
                "frozen_source_sha256": sha256_file(args.cat_frozen),
                "evaluation_rows": int(evaluation.sum()),
                "target_2023_read": False,
            },
        )


def _aggregate(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    return {key: float(np.asarray(value).mean()) for key, value in metrics.items()}


def _metric_delta(
    candidate: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> dict[str, float]:
    return {
        f"{key}_delta": float(np.mean(candidate[key].astype(float) - reference[key].astype(float)))
        for key in ("aucst", "early_aucst", "mean_wrong", "early_wrong", "final_info")
    }


def _cluster_bootstrap(values: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    groups, inverse = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    counts = np.bincount(inverse, minlength=len(groups)).astype(np.float64)
    means = np.bincount(inverse, weights=values, minlength=len(groups)) / counts
    if len(groups) < 2:
        return {"status": "not_computed", "n_clusters": int(len(groups))}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_REPLICATES, 16):
        stop = min(start + 16, BOOTSTRAP_REPLICATES)
        sample = rng.integers(0, len(means), size=(stop - start, len(means)))
        draws[start:stop] = means[sample].mean(axis=1)
    return {
        "status": "paired_equal_cluster_bootstrap",
        "parcel_mean": float(values.mean()),
        "equal_cluster_mean": float(means.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "n_clusters": int(len(groups)),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
    }


def audit_case(case: AuditCase, batch_size: int) -> dict[str, Any]:
    print(
        f"solve dataset={case.dataset} seed={case.seed} n={len(case.labels)} "
        f"theta={case.theta:.4f} lambda={case.history_lambda:.4f}",
        flush=True,
    )
    solved = solve_rich_action_oracles(
        case.history, case.current, case.labels, case.hierarchy, case.theta,
        batch_size=batch_size,
    )
    reference = solved["history_fixed"]["metrics_per_parcel"]
    defer = solved["history_defer"]
    assert isinstance(defer, OracleResult)
    families: dict[str, Any] = {}
    for name in ("history_defer", "global_attenuation", "branch_local_attenuation"):
        result = solved[name]
        assert isinstance(result, OracleResult)
        versus_reference = _metric_delta(result.metrics_per_parcel, reference)
        versus_defer = _metric_delta(result.metrics_per_parcel, defer.metrics_per_parcel)
        ref_aucst_diff = result.metrics_per_parcel["aucst"] - reference["aucst"]
        defer_aucst_diff = (
            result.metrics_per_parcel["aucst"] - defer.metrics_per_parcel["aucst"]
        )
        families[name] = {
            "aggregate": _aggregate(result.metrics_per_parcel),
            "versus_history_fixed": versus_reference,
            "versus_history_defer": versus_defer,
            "action_summary": result.action_summary,
            "aucst_delta_vs_reference_bootstrap": _cluster_bootstrap(
                ref_aucst_diff, case.clusters
            ),
            "aucst_delta_vs_defer_bootstrap": _cluster_bootstrap(
                defer_aucst_diff, case.clusters
            ),
        }
    branch = families["branch_local_attenuation"]
    r1 = bool(
        branch["versus_history_fixed"]["aucst_delta"] >= 0.010
        and branch["versus_history_fixed"]["mean_wrong_delta"] <= 0.002
    )
    r2 = bool(branch["versus_history_defer"]["aucst_delta"] >= 0.002)
    row = {
        "dataset": case.dataset,
        "seed": case.seed,
        "n_evaluation": int(len(case.labels)),
        "theta": case.theta,
        "history_lambda": case.history_lambda,
        "alpha_grid": ALPHA_GRID.tolist(),
        "reference": _aggregate(reference),
        "families": families,
        "gate": {"R1_absolute_headroom": r1, "R2_nontrivial_action_headroom": r2},
        "cluster_kind": case.cluster_kind,
        "hierarchy_fingerprint": tree_fingerprint(case.hierarchy),
        "provenance": case.provenance,
    }
    print(
        f"done dataset={case.dataset} seed={case.seed} "
        f"branch_delta={branch['versus_history_fixed']['aucst_delta']:+.6f} "
        f"beyond_defer={branch['versus_history_defer']['aucst_delta']:+.6f}",
        flush=True,
    )
    return row


def dataset_verdict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    increments = [
        row["families"]["branch_local_attenuation"]["versus_history_defer"]["aucst_delta"]
        for row in rows
    ]
    r1_all = all(row["gate"]["R1_absolute_headroom"] for row in rows)
    r2_all = all(row["gate"]["R2_nontrivial_action_headroom"] for row in rows)
    r3 = all(value > 0 for value in increments)
    if r1_all and r2_all and r3:
        verdict = "ACTION_SPACE_SUPPORTED_ON_DATASET"
    elif any(value > 0 for value in increments):
        verdict = "DEFER_ONLY_OR_UNSTABLE_HEADROOM"
    else:
        verdict = "NO_RICH_ACTION_HEADROOM"
    return {
        "R1_all_seeds": r1_all,
        "R2_all_seeds": r2_all,
        "R3_positive_every_seed": r3,
        "branch_beyond_defer_by_seed": {
            str(row["seed"]): value for row, value in zip(rows, increments)
        },
        "verdict": verdict,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    loaders = {
        "nrw": _nrw_cases,
        "sandboxnl": _sandbox_cases,
        "catcrops": _catcrops_cases,
    }
    rows = [audit_case(case, args.batch_size) for case in loaders[args.dataset](args)]
    payload = {
        "schema_version": 1,
        "experiment": "PTCR frozen rich-action oracle audit",
        "dataset": args.dataset,
        "rows": rows,
        "dataset_gate": dataset_verdict(rows),
        "provenance": {
            "protocol": "PTCR_RICH_ACTION_ORACLE_PROTOCOL_2026-07-30.md",
            "code_commit": _git_commit(),
            "code_sha256": _code_sha256(),
            "alpha_grid": ALPHA_GRID.tolist(),
            "label_aware_oracle_not_deployable": True,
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
    ap.add_argument("--dataset", required=True, choices=("catcrops", "nrw", "sandboxnl"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=4096)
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
