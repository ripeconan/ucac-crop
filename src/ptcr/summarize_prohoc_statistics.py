"""Source-selected ProHOC versus HSC paired NUTS3 bootstrap summary."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.evaluate_hsc import _manifest_codes
from ptcr.hsc import EncodedTargets, HcatHierarchy
from ptcr.statistics import paired_cluster_bootstrap

_RISKS = (0.05, 0.1, 0.2)


def per_sample_hcat_auc(
    hierarchy: HcatHierarchy,
    predictions: np.ndarray,
    targets: EncodedTargets,
    cutoffs: list[int],
) -> np.ndarray:
    values = np.asarray(predictions)
    if values.shape != (len(targets.deepest_supported), len(cutoffs)):
        raise ValueError("HCAT trajectory does not match targets and cutoffs")
    rows = np.arange(len(values))[:, None]
    correct = targets.correct_nodes[rows, values]
    information = hierarchy.information_coverage[values]
    correct_information = correct * information
    x = np.asarray([0, *cutoffs], dtype=np.float64)
    y = np.concatenate(
        [np.zeros((len(values), 1)), correct_information], axis=1
    )
    return np.trapezoid(y, x, axis=1) / x[-1]


def _validation_final(metrics: dict[str, Any], cutoff: int) -> dict[str, Any]:
    return metrics["per_cutoff"][str(cutoff)]


def _select_prohoc(
    metrics: dict[str, Any], risk: float, cutoff: int
) -> tuple[str, dict[str, Any]]:
    feasible = []
    for beta, values in metrics["root_betas"].items():
        validation = values["validation"]
        wrong = float(_validation_final(validation, cutoff)["wrong_branch_rate"])
        if wrong <= risk + 1e-12:
            feasible.append((float(validation["auc_correct_information_time"]), beta, validation))
    if not feasible:
        raise RuntimeError(f"no ProHOC beta satisfies source validation risk {risk}")
    _, beta, validation = max(feasible, key=lambda value: value[0])
    return beta, validation


def _select_hsc(
    metrics: dict[str, Any], risk: float, cutoff: int
) -> tuple[str, str, dict[str, Any]]:
    feasible = []
    for rule in ("climbing", "max_coverage"):
        variants = metrics["monotone_projection"][rule][str(risk)]["validation"]
        for variant in ("independent", "projected"):
            validation = variants[variant]
            wrong = float(_validation_final(validation, cutoff)["wrong_branch_rate"])
            if wrong <= risk + 1e-12:
                feasible.append(
                    (
                        float(validation["auc_correct_information_time"]),
                        rule,
                        variant,
                        validation,
                    )
                )
    if not feasible:
        raise RuntimeError(f"no HSC trajectory satisfies source validation risk {risk}")
    _, rule, variant, validation = max(feasible, key=lambda value: value[0])
    return rule, variant, validation


def _nuts3(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        return np.asarray([row["nuts3"] for row in csv.DictReader(handle)])


def _strata(values: np.ndarray, unseen: np.ndarray) -> dict[str, dict[str, float | int]]:
    result = {}
    for name, mask in (("source_seen", ~unseen), ("source_unseen", unseen)):
        result[name] = {"samples": int(mask.sum()), "mean": float(values[mask].mean())}
    return result


def _comparison(
    hierarchy: HcatHierarchy,
    prohoc: np.ndarray,
    hsc: np.ndarray,
    oracle: np.ndarray,
    targets: EncodedTargets,
    clusters: np.ndarray,
    cutoffs: list[int],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    prohoc_auc = per_sample_hcat_auc(hierarchy, prohoc, targets, cutoffs)
    hsc_auc = per_sample_hcat_auc(hierarchy, hsc, targets, cutoffs)
    oracle_auc = per_sample_hcat_auc(hierarchy, oracle, targets, cutoffs)
    rows = np.arange(len(prohoc))
    prohoc_correct = targets.correct_nodes[rows, prohoc[:, -1]]
    hsc_correct = targets.correct_nodes[rows, hsc[:, -1]]
    prohoc_coverage = hierarchy.information_coverage[prohoc[:, -1]]
    hsc_coverage = hierarchy.information_coverage[hsc[:, -1]]
    difference = prohoc_auc - hsc_auc
    return {
        "prohoc_minus_hsc_auc": paired_cluster_bootstrap(
            prohoc_auc, hsc_auc, clusters, replicates=replicates, seed=seed
        ),
        "prohoc_wrong_branch_reduction": paired_cluster_bootstrap(
            prohoc_correct.astype(float),
            hsc_correct.astype(float),
            clusters,
            replicates=replicates,
            seed=seed,
        ),
        "prohoc_minus_hsc_terminal_coverage": paired_cluster_bootstrap(
            prohoc_coverage,
            hsc_coverage,
            clusters,
            replicates=replicates,
            seed=seed,
        ),
        "hindsight_oracle_minus_prohoc_auc": paired_cluster_bootstrap(
            oracle_auc, prohoc_auc, clusters, replicates=replicates, seed=seed
        ),
        "auc_difference_by_source_seen": _strata(
            difference, targets.source_unseen
        ),
        "arrays": {
            "prohoc_auc": prohoc_auc,
            "hsc_auc": hsc_auc,
            "oracle_auc": oracle_auc,
        },
    }


def summarize(stage_root: Path, base_seed42: Path, replicates: int, seed: int) -> dict[str, Any]:
    runs: dict[str, Any] = {}
    pooled: dict[float, list[dict[str, np.ndarray]]] = {risk: [] for risk in _RISKS}
    reference: tuple[tuple[str, ...], np.ndarray, list[int]] | None = None
    for run_seed in (42, 0, 7):
        root = stage_root / "euro_open_source" / f"transformer_seed{run_seed}"
        logits = base_seed42 if run_seed == 42 else root / "fine_logits"
        hsc_root = root / "hsc"
        prohoc_root = root / "prohoc"
        oracle_root = root / "hindsight_oracle"
        for marker in (
            logits / "_SUCCESS",
            hsc_root / "artifacts" / "_SUCCESS",
            prohoc_root / "artifacts" / "_SUCCESS",
            oracle_root / "artifacts" / "_SUCCESS",
        ):
            if not marker.is_file():
                raise FileNotFoundError(marker)
        metadata = json.loads((logits / "metadata.json").read_text(encoding="utf-8"))
        classes = tuple(str(value) for value in metadata["classes"])
        cutoffs = [int(value) for value in metadata["cutoff_days"]]
        hierarchy = HcatHierarchy.from_classes(classes)
        codes = _manifest_codes(logits / "target_test_manifest.csv")
        targets = hierarchy.encode_targets(codes)
        clusters = _nuts3(logits / "target_test_manifest.csv")
        if reference is None:
            reference = (codes, clusters, cutoffs)
        elif reference[0] != codes or not np.array_equal(reference[1], clusters):
            raise ValueError("EuroCrops target order differs across seeds")
        hsc_metrics = json.loads((hsc_root / "metrics.json").read_text(encoding="utf-8"))
        prohoc_metrics = json.loads(
            (prohoc_root / "metrics.json").read_text(encoding="utf-8")
        )
        oracle = np.load(
            oracle_root / "artifacts" / "target_test_predictions.npy", mmap_mode="r"
        )
        run_result: dict[str, Any] = {}
        for risk in _RISKS:
            beta, prohoc_validation = _select_prohoc(prohoc_metrics, risk, cutoffs[-1])
            rule, variant, hsc_validation = _select_hsc(
                hsc_metrics, risk, cutoffs[-1]
            )
            beta_tag = beta.replace("-", "m").replace(".", "p")
            risk_tag = str(risk).replace(".", "p")
            prohoc = np.load(
                prohoc_root
                / "artifacts"
                / f"root_beta_{beta_tag}_target_test_predictions.npy",
                mmap_mode="r",
            )
            hsc = np.load(
                hsc_root
                / "artifacts"
                / f"{rule}_risk_{risk_tag}_target_test_{variant}.npy",
                mmap_mode="r",
            )
            comparison = _comparison(
                hierarchy,
                prohoc,
                hsc,
                oracle,
                targets,
                clusters,
                cutoffs,
                replicates,
                seed,
            )
            arrays = comparison.pop("arrays")
            pooled[risk].append(arrays)
            run_result[str(risk)] = {
                "source_selected_prohoc_beta": beta,
                "source_selected_hsc": {"rule": rule, "variant": variant},
                "prohoc_validation_auc": prohoc_validation[
                    "auc_correct_information_time"
                ],
                "hsc_validation_auc": hsc_validation[
                    "auc_correct_information_time"
                ],
                **comparison,
            }
        runs[str(run_seed)] = run_result

    assert reference is not None
    pooled_result: dict[str, Any] = {}
    for risk, pieces in pooled.items():
        prohoc_auc = np.stack([item["prohoc_auc"] for item in pieces]).mean(axis=0)
        hsc_auc = np.stack([item["hsc_auc"] for item in pieces]).mean(axis=0)
        oracle_auc = np.stack([item["oracle_auc"] for item in pieces]).mean(axis=0)
        pooled_result[str(risk)] = {
            "seed_averaged_prohoc_minus_hsc_auc": paired_cluster_bootstrap(
                prohoc_auc,
                hsc_auc,
                reference[1],
                replicates=replicates,
                seed=seed,
            ),
            "seed_averaged_hindsight_oracle_minus_prohoc_auc": paired_cluster_bootstrap(
                oracle_auc,
                prohoc_auc,
                reference[1],
                replicates=replicates,
                seed=seed,
            ),
        }
    return {
        "schema_version": 1,
        "protocol": "source-selected ProHOC versus HSC on open-source HCAT",
        "selection": "maximize source-validation AUC subject to source-validation final wrong-branch risk",
        "cluster": "NUTS3",
        "replicates": replicates,
        "bootstrap_seed": seed,
        "runs": runs,
        "seed_averaged": pooled_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--base-seed42", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = summarize(
        args.stage_root, args.base_seed42, args.replicates, args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
