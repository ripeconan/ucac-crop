"""Paired cluster-bootstrap summary for CatCrops hierarchy trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.statistics import paired_cluster_bootstrap


def per_sample_auc_correct_information(
    predictions: np.ndarray, labels: np.ndarray, cutoffs: list[int]
) -> np.ndarray:
    values = np.asarray(predictions)
    targets = np.asarray(labels)
    if values.shape != (len(targets), len(cutoffs)):
        raise ValueError("trajectory does not match labels and cutoffs")
    correct_information = (values > 0) & ((values - 1) == targets[:, None])
    x = np.asarray([0, *cutoffs], dtype=np.float64)
    y = np.concatenate(
        [np.zeros((len(values), 1), dtype=np.float64), correct_information], axis=1
    )
    return np.trapezoid(y, x, axis=1) / x[-1]


def _strata(values: np.ndarray, strata: np.ndarray) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for level in np.unique(strata):
        mask = strata == level
        result[str(level)] = {"samples": int(mask.sum()), "mean": float(values[mask].mean())}
    return result


def _bootstrap_metrics(
    candidate: np.ndarray,
    baseline: np.ndarray,
    oracle: np.ndarray,
    labels: np.ndarray,
    regions: np.ndarray,
    clusters: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    candidate_auc = per_sample_auc_correct_information(candidate, labels, _CUTOFFS)
    baseline_auc = per_sample_auc_correct_information(baseline, labels, _CUTOFFS)
    oracle_auc = per_sample_auc_correct_information(oracle, labels, _CUTOFFS)
    candidate_wrong = (candidate[:, -1] > 0) & ((candidate[:, -1] - 1) != labels)
    baseline_wrong = (baseline[:, -1] > 0) & ((baseline[:, -1] - 1) != labels)
    candidate_coverage = candidate[:, -1] > 0
    baseline_coverage = baseline[:, -1] > 0
    auc_difference = candidate_auc - baseline_auc
    return {
        "projected_minus_independent_auc": paired_cluster_bootstrap(
            candidate_auc,
            baseline_auc,
            clusters,
            replicates=replicates,
            seed=seed,
        ),
        "projected_wrong_branch_reduction": paired_cluster_bootstrap(
            -candidate_wrong.astype(float),
            -baseline_wrong.astype(float),
            clusters,
            replicates=replicates,
            seed=seed,
        ),
        "projected_minus_independent_terminal_coverage": paired_cluster_bootstrap(
            candidate_coverage.astype(float),
            baseline_coverage.astype(float),
            clusters,
            replicates=replicates,
            seed=seed,
        ),
        "hindsight_oracle_minus_projected_auc": paired_cluster_bootstrap(
            oracle_auc,
            candidate_auc,
            clusters,
            replicates=replicates,
            seed=seed,
        ),
        "auc_difference_by_class": _strata(auc_difference, labels),
        "auc_difference_by_region": _strata(auc_difference, regions),
    }


_CUTOFFS = [30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364]
_RISKS = (0.05, 0.1, 0.2)


def summarize(stage_root: Path, replicates: int, seed: int) -> dict[str, Any]:
    runs: dict[str, Any] = {}
    pooled_inputs: dict[tuple[str, float], list[tuple[np.ndarray, ...]]] = {}
    reference: tuple[np.ndarray, ...] | None = None
    for model in ("transformer", "tempcnn", "gru"):
        for history in ("current_year", "two_year"):
            for run_seed in (42, 0, 7):
                name = f"{model}_{history}_seed{run_seed}"
                logits = stage_root / "catcrops_logits" / name
                artifacts = stage_root / "catcrops_flat_hsc" / name / "artifacts"
                oracle_dir = stage_root / "catcrops_hindsight_oracle" / name / "artifacts"
                for marker in (logits / "_SUCCESS", artifacts / "_SUCCESS", oracle_dir / "_SUCCESS"):
                    if not marker.is_file():
                        raise FileNotFoundError(marker)
                mask = np.load(logits / "target_exclude_same_id_mask.npy")
                labels = np.load(logits / "target_test_labels.npy")[mask]
                regions = np.load(logits / "target_test_regions.npy")[mask]
                parcels = np.load(logits / "target_test_parcel_ids.npy")[mask]
                clusters = np.char.add(
                    np.char.add(regions.astype(str), "|"), parcels.astype(str)
                )
                oracle = np.load(
                    oracle_dir / "target_exclude_same_id_predictions.npy", mmap_mode="r"
                )
                current_reference = (labels, regions, parcels, clusters)
                if reference is None:
                    reference = tuple(np.asarray(value) for value in current_reference)
                elif not all(
                    np.array_equal(left, right)
                    for left, right in zip(reference[:3], current_reference[:3])
                ):
                    raise ValueError("CatCrops target ordering differs across frozen checkpoints")
                run_result: dict[str, Any] = {}
                for risk in _RISKS:
                    tag = str(risk).replace(".", "p")
                    independent = np.load(
                        artifacts
                        / f"risk_{tag}_target_exclude_same_id_independent.npy",
                        mmap_mode="r",
                    )
                    projected = np.load(
                        artifacts / f"risk_{tag}_target_exclude_same_id_projected.npy",
                        mmap_mode="r",
                    )
                    # Per-run bootstrap is reserved for the pre-registered
                    # primary Transformer; other encoders remain descriptive.
                    if model == "transformer":
                        run_result[str(risk)] = _bootstrap_metrics(
                            projected,
                            independent,
                            oracle,
                            labels,
                            regions,
                            clusters,
                            replicates,
                            seed,
                        )
                        pooled_inputs.setdefault((history, risk), []).append(
                            (
                                per_sample_auc_correct_information(
                                    projected, labels, _CUTOFFS
                                ),
                                per_sample_auc_correct_information(
                                    independent, labels, _CUTOFFS
                                ),
                                per_sample_auc_correct_information(oracle, labels, _CUTOFFS),
                            )
                        )
                    else:
                        projected_auc = per_sample_auc_correct_information(
                            projected, labels, _CUTOFFS
                        )
                        independent_auc = per_sample_auc_correct_information(
                            independent, labels, _CUTOFFS
                        )
                        run_result[str(risk)] = {
                            "projected_minus_independent_auc_mean": float(
                                (projected_auc - independent_auc).mean()
                            ),
                            "hindsight_oracle_minus_projected_auc_mean": float(
                                (
                                    per_sample_auc_correct_information(
                                        oracle, labels, _CUTOFFS
                                    )
                                    - projected_auc
                                ).mean()
                            ),
                        }
                runs[name] = run_result

    assert reference is not None
    clusters = reference[3]
    pooled: dict[str, Any] = {}
    for (history, risk), pieces in pooled_inputs.items():
        candidate = np.stack([part[0] for part in pieces]).mean(axis=0)
        baseline = np.stack([part[1] for part in pieces]).mean(axis=0)
        oracle = np.stack([part[2] for part in pieces]).mean(axis=0)
        pooled.setdefault(history, {})[str(risk)] = {
            "seed_averaged_projected_minus_independent_auc": paired_cluster_bootstrap(
                candidate,
                baseline,
                clusters,
                replicates=replicates,
                seed=seed,
            ),
            "seed_averaged_hindsight_oracle_minus_projected_auc": paired_cluster_bootstrap(
                oracle,
                candidate,
                clusters,
                replicates=replicates,
                seed=seed,
            ),
        }
    return {
        "schema_version": 1,
        "protocol": "CatCrops exclude-same-ID paired cluster bootstrap",
        "cluster": "(region, parcel_id)",
        "replicates": replicates,
        "confidence": 0.95,
        "bootstrap_seed": seed,
        "cutoff_days": _CUTOFFS,
        "primary_runs": "Transformer, separately by history and seed",
        "runs": runs,
        "transformer_seed_averaged": pooled,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = summarize(args.stage_root, args.replicates, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
