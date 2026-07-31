"""Evaluate SITCal against uncalibrated dense HSC on one consensus tree."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.confusion_tree import load_tree_artifact, tree_fingerprint
from ptcr.eval_occupancy_ltt import (
    _file_sha256,
    _paired_bootstrap_mean_ci,
    _parcel_ids_hash,
    three_way_partition,
)
from ptcr.evaluate_catcrops_adapt_select_certify import N_ADAPT, N_CERT, SPLIT_SEED
from ptcr.evaluate_catcrops_capf import (
    DEVELOPMENT_SEEDS,
    PROSPECTIVE_SEEDS,
    _method_result_with_margin,
    power_aware_risk_margin,
)
from ptcr.prefix_ltt_cache import prefix_loss_matrix
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    hsc_independent_grid,
)
from ptcr.train_catcrops_sitcal import (
    SeedInvariantTreeCalibrator,
    _calibrate_numpy,
    _softmax,
)


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _evaluate_posterior(
    hierarchy: Any,
    posterior: np.ndarray,
    labels: np.ndarray,
    adapt_idx: np.ndarray,
    cert_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    independent = hsc_independent_grid(hierarchy, posterior, DENSE_HSC_GRID)
    nodes, aucst, wrong = _project_and_metrics(hierarchy, independent, labels)
    offline, offline_values = _method_result_with_margin(
        parameters=DENSE_HSC_GRID.tolist(),
        utility=aucst,
        loss=wrong,
        adapt_idx=adapt_idx,
        cert_idx=cert_idx,
        test_idx=test_idx,
        risk_margin=power_aware_risk_margin(False),
    )
    prefix_loss = prefix_loss_matrix(hierarchy, nodes, labels)
    prefix, prefix_values = _method_result_with_margin(
        parameters=DENSE_HSC_GRID.tolist(),
        utility=aucst,
        loss=prefix_loss,
        adapt_idx=adapt_idx,
        cert_idx=cert_idx,
        test_idx=test_idx,
        risk_margin=power_aware_risk_margin(True),
    )
    return {"offline": offline, "prefix": prefix}, {
        "offline": offline_values,
        "prefix": prefix_values,
    }


def _load_model(artifact_dir: Path, device: torch.device):
    if not (artifact_dir / "_SUCCESS").is_file():
        raise ValueError(f"incomplete SITCal artifact: {artifact_dir}")
    checkpoint = torch.load(
        artifact_dir / "best.pt", map_location=device, weights_only=True
    )
    model = SeedInvariantTreeCalibrator(
        int(checkpoint["classes"]),
        int(checkpoint["cutoffs"]),
        int(checkpoint["hidden"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    hierarchy, tree_metadata = load_tree_artifact(
        artifact_dir / "consensus_tree.npz"
    )
    metadata = json.loads(
        (artifact_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata["consensus_tree"] != tree_fingerprint(hierarchy):
        raise ValueError("SITCal metadata and tree artifact differ")
    return model, hierarchy, metadata, tree_metadata


def _load_case_specifications(
    logits_specs: list[str], trajectory_specs: list[str], expected: list[int]
) -> list[tuple[int, Path, Path]]:
    def parse(specifications: list[str]) -> dict[int, Path]:
        result: dict[int, Path] = {}
        for specification in specifications:
            seed_text, separator, path_text = specification.partition("=")
            if not separator:
                raise ValueError(f"case must be SEED=PATH: {specification}")
            seed = int(seed_text)
            if seed in result:
                raise ValueError(f"duplicate seed {seed}")
            result[seed] = Path(path_text)
        return result

    logits = parse(logits_specs)
    trajectories = parse(trajectory_specs)
    if sorted(logits) != expected or sorted(trajectories) != expected:
        raise ValueError(f"expected exactly seeds {expected}")
    return [(seed, logits[seed], trajectories[seed]) for seed in expected]


def _evaluate_seed(
    seed: int,
    logits_dir: Path,
    trajectory_path: Path,
    model: SeedInvariantTreeCalibrator,
    hierarchy: Any,
    device: torch.device,
    alignment: dict[str, str] | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    logits_metadata = json.loads(
        (logits_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if int(logits_metadata["seed"]) != seed:
        raise ValueError(f"seed/logit-cache mismatch: {logits_dir}")
    raw_full = np.load(logits_dir / "target_test_logits.npy", mmap_mode="r")
    mask = np.load(logits_dir / "target_exclude_same_id_mask.npy").astype(bool)
    raw_labels = np.load(logits_dir / "target_test_labels.npy").astype(np.int64)
    raw_logits = np.asarray(raw_full[mask], dtype=np.float32)
    labels = raw_labels[mask]
    with np.load(trajectory_path, allow_pickle=False) as cache:
        cache_metadata = json.loads(str(cache["metadata_json"].item()))
        cached_labels = cache["labels"].astype(np.int64)
        regions = cache["regions"].astype(str)
        parcel_ids = cache["parcel_ids"].astype(str)
    if not np.array_equal(labels, cached_labels):
        raise ValueError(f"target labels differ between caches for seed {seed}")
    if not logits_metadata["checkpoint_sha256"].startswith(
        cache_metadata["baseline_checkpoint_hash"]
    ):
        raise ValueError(f"backbone checkpoint differs between caches for seed {seed}")
    uncalibrated = _softmax(raw_logits)
    calibrated = _calibrate_numpy(model, raw_logits, device, batch_size=1024)
    if not np.all(np.isfinite(calibrated)) or not np.allclose(
        calibrated.sum(axis=-1), 1.0, atol=2e-6
    ):
        raise ValueError(f"invalid calibrated posterior for seed {seed}")

    cluster_ids = np.char.add(np.char.add(regions, "::"), parcel_ids)
    if len(np.unique(cluster_ids)) != len(labels):
        raise ValueError(f"duplicate target deployment units for seed {seed}")
    current_alignment = {
        "labels_sha256": _array_sha256(labels),
        "regions_sha256": _array_sha256(np.char.encode(regions, "utf-8")),
        "parcel_ids_sha256": _array_sha256(np.char.encode(parcel_ids, "utf-8")),
    }
    if alignment is not None and current_alignment != alignment:
        raise ValueError("target rows differ across backbone seeds")
    adapt_idx, cert_idx, test_idx = three_way_partition(
        len(labels), N_ADAPT, N_CERT, SPLIT_SEED
    )
    baseline, baseline_values = _evaluate_posterior(
        hierarchy, uncalibrated, labels, adapt_idx, cert_idx, test_idx
    )
    sitcal, sitcal_values = _evaluate_posterior(
        hierarchy, calibrated, labels, adapt_idx, cert_idx, test_idx
    )
    comparisons: dict[str, Any] = {}
    for estimand in ("offline", "prefix"):
        mean, low, high = _paired_bootstrap_mean_ci(
            sitcal_values[estimand] - baseline_values[estimand]
        )
        comparisons[f"{estimand}_sitcal_minus_uncalibrated"] = {
            "mean": mean,
            "ci95": [low, high],
        }
    return {
        "backbone_seed": seed,
        "n_target": len(labels),
        "n_adapt": len(adapt_idx),
        "n_cert": len(cert_idx),
        "n_test": len(test_idx),
        "methods": {"sitcal": sitcal, "uncalibrated_dense_hsc": baseline},
        "comparisons": comparisons,
        "provenance": {
            "logits_dir": str(logits_dir),
            "trajectory_cache": str(trajectory_path),
            "target_logits_hash": _file_sha256(logits_dir / "target_test_logits.npy"),
            "trajectory_cache_hash": _file_sha256(trajectory_path),
            "backbone_checkpoint_hash": logits_metadata["checkpoint_sha256"],
            "cached_backbone_checkpoint_hash": cache_metadata["baseline_checkpoint_hash"],
            "adapt_parcel_ids_hash": _parcel_ids_hash(cluster_ids[adapt_idx].tolist()),
            "cert_parcel_ids_hash": _parcel_ids_hash(cluster_ids[cert_idx].tolist()),
            "test_parcel_ids_hash": _parcel_ids_hash(cluster_ids[test_idx].tolist()),
        },
    }, current_alignment


def summarize_sitcal(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"mode": mode}
    for estimand in ("offline", "prefix"):
        values = [
            row["comparisons"][f"{estimand}_sitcal_minus_uncalibrated"]
            for row in rows
        ]
        method = [row["methods"]["sitcal"][estimand] for row in rows]
        summary[estimand] = {
            "positive_ci_seeds": sum(value["ci95"][0] > 0.0 for value in values),
            "negative_ci_seeds": sum(value["ci95"][1] < 0.0 for value in values),
            "noninferior_ci_seeds_margin_minus_0_005": sum(
                value["ci95"][0] > -0.005 for value in values
            ),
            "mean_delta_aucst": float(np.mean([value["mean"] for value in values])),
            "non_root_deployments": sum(
                value["deployed"] != "ROOT_fallback" for value in method
            ),
        }
    if mode == "development":
        passed = all(
            summary[estimand]["negative_ci_seeds"] == 0
            and summary[estimand]["positive_ci_seeds"] >= 5
            and summary[estimand]["mean_delta_aucst"] >= 0.01
            and summary[estimand]["non_root_deployments"] >= 7
            for estimand in ("offline", "prefix")
        )
    else:
        passed = all(
            summary[estimand]["noninferior_ci_seeds_margin_minus_0_005"] == 5
            and summary[estimand]["positive_ci_seeds"] >= 3
            and summary[estimand]["mean_delta_aucst"] >= 0.01
            and summary[estimand]["non_root_deployments"] >= 4
            for estimand in ("offline", "prefix")
        )
    summary["gate_passed"] = passed
    return summary


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"backbone_seed": row["backbone_seed"]}
    for estimand in ("offline", "prefix"):
        calibrated = row["methods"]["sitcal"][estimand]
        baseline = row["methods"]["uncalibrated_dense_hsc"][estimand]
        comparison = row["comparisons"][f"{estimand}_sitcal_minus_uncalibrated"]
        result[f"{estimand}_sitcal_selected"] = calibrated["adaptation_selected"]
        result[f"{estimand}_sitcal_certified"] = calibrated["certificate"]["certified"]
        result[f"{estimand}_sitcal_aucst"] = calibrated["test_aucst"]
        result[f"{estimand}_baseline_aucst"] = baseline["test_aucst"]
        result[f"{estimand}_delta"] = comparison["mean"]
        result[f"{estimand}_ci_low"] = comparison["ci95"][0]
        result[f"{estimand}_ci_high"] = comparison["ci95"][1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--logits-cache", action="append", required=True, help="SEED=DIR")
    parser.add_argument("--trajectory-cache", action="append", required=True, help="SEED=NPZ")
    parser.add_argument("--mode", choices=("development", "prospective"), required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    expected = DEVELOPMENT_SEEDS if args.mode == "development" else PROSPECTIVE_SEEDS
    cases = _load_case_specifications(
        args.logits_cache, args.trajectory_cache, expected
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, hierarchy, metadata, tree_metadata = _load_model(args.artifact, device)
    rows: list[dict[str, Any]] = []
    alignment: dict[str, str] | None = None
    for position, (seed, logits_dir, trajectory_path) in enumerate(cases, start=1):
        row, current_alignment = _evaluate_seed(
            seed,
            logits_dir,
            trajectory_path,
            model,
            hierarchy,
            device,
            alignment,
        )
        alignment = current_alignment
        rows.append(row)
        off = row["comparisons"]["offline_sitcal_minus_uncalibrated"]["mean"]
        pre = row["comparisons"]["prefix_sitcal_minus_uncalibrated"]["mean"]
        print(
            f"[{position}/{len(expected)}] seed={seed} offline={off:.6f} prefix={pre:.6f}",
            flush=True,
        )
    for key in ("adapt_parcel_ids_hash", "cert_parcel_ids_hash", "test_parcel_ids_hash"):
        if len({row["provenance"][key] for row in rows}) != 1:
            raise ValueError(f"{key} differs across target backbone seeds")
    payload = {
        "status": "COMPLETE",
        "method": "Seed-Invariant Tree Calibration",
        "acronym": "SITCal",
        "mode": args.mode,
        "artifact_hash": _file_sha256(args.artifact / "best.pt"),
        "tree_artifact_hash": _file_sha256(args.artifact / "consensus_tree.npz"),
        "consensus_tree": tree_fingerprint(hierarchy),
        "tree_metadata": tree_metadata,
        "training_best_config": metadata["best_config"],
        "protocol": {
            "n_adapt": N_ADAPT,
            "n_cert": N_CERT,
            "split_seed": SPLIT_SEED,
            "offline_risk_margin": power_aware_risk_margin(False),
            "prefix_risk_margin": power_aware_risk_margin(True),
            "hsc_grid": DENSE_HSC_GRID.tolist(),
        },
        "summary": summarize_sitcal(rows, args.mode),
        "rows": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_rows = [_csv_row(row) for row in rows]
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
