"""Decompose SITCal target regressions into posterior and selection effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.evaluate_catcrops_sitcal import _load_model
from ptcr.prefix_ltt_cache import prefix_loss_matrix
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    hsc_independent_grid,
)
from ptcr.train_catcrops_sitcal import _calibrate_numpy, _softmax


def _parse_cases(specifications: list[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for specification in specifications:
        seed_text, separator, path_text = specification.partition("=")
        if not separator:
            raise ValueError(f"case must be SEED=PATH: {specification}")
        seed = int(seed_text)
        if seed in result:
            raise ValueError(f"duplicate seed {seed}")
        result[seed] = Path(path_text)
    if not result:
        raise ValueError("at least one case is required")
    return result


def decompose_selected_delta(
    baseline: np.ndarray,
    transformed: np.ndarray,
    baseline_index: int,
    transformed_index: int,
) -> dict[str, float]:
    """Exact Oaxaca-style decomposition at two selected candidate indices."""

    baseline_values = np.asarray(baseline, dtype=np.float64)
    transformed_values = np.asarray(transformed, dtype=np.float64)
    if baseline_values.shape != transformed_values.shape or baseline_values.ndim != 1:
        raise ValueError("candidate utility arrays must be aligned vectors")
    posterior_effect = float(
        transformed_values[baseline_index] - baseline_values[baseline_index]
    )
    selection_effect = float(
        transformed_values[transformed_index] - transformed_values[baseline_index]
    )
    total = float(
        transformed_values[transformed_index] - baseline_values[baseline_index]
    )
    if not np.isclose(total, posterior_effect + selection_effect):
        raise RuntimeError("delta decomposition does not close")
    return {
        "total_delta": total,
        "posterior_effect_at_baseline_threshold": posterior_effect,
        "selection_effect_with_transformed_posterior": selection_effect,
    }


def _posterior_scores(
    hierarchy: Any, posterior: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    rows = np.arange(len(labels))[:, None]
    cutoffs = np.arange(posterior.shape[1])[None, :]
    true_probability = posterior[rows, cutoffs, labels[:, None]]
    predictions = posterior.argmax(axis=-1)
    descendants = np.asarray(hierarchy.descendants, dtype=np.float32)
    node_mass = posterior @ descendants.T
    node_target = descendants[:, labels].T[:, None, :]
    return {
        "leaf_accuracy": float((predictions == labels[:, None]).mean()),
        "leaf_accuracy_by_cutoff": (predictions == labels[:, None]).mean(axis=0).tolist(),
        "leaf_nll": float(-np.log(np.clip(true_probability, 1e-12, 1.0)).mean()),
        "tree_brier_nonroot": float(
            np.square(node_mass[:, :, 1:] - node_target[:, :, 1:]).mean()
        ),
    }


def _candidate_curves(
    hierarchy: Any, posterior: np.ndarray, labels: np.ndarray, test_idx: np.ndarray
) -> dict[str, np.ndarray]:
    independent = hsc_independent_grid(hierarchy, posterior, DENSE_HSC_GRID)
    nodes, aucst, wrong = _project_and_metrics(hierarchy, independent, labels)
    prefix = prefix_loss_matrix(hierarchy, nodes, labels)
    return {
        "utility": aucst[:, test_idx].mean(axis=1),
        "offline_risk": wrong[:, test_idx].mean(axis=1),
        "prefix_risk_max": prefix[:, test_idx].mean(axis=1).max(axis=1),
    }


def _oracle(curves: dict[str, np.ndarray], risk_key: str) -> dict[str, Any]:
    feasible = curves[risk_key] <= 0.10
    if not np.any(feasible):
        return {"threshold": None, "aucst": 0.0, "risk": None}
    utilities = np.where(feasible, curves["utility"], -np.inf)
    selected = int(np.argmax(utilities))
    return {
        "threshold": float(DENSE_HSC_GRID[selected]),
        "aucst": float(curves["utility"][selected]),
        "risk": float(curves[risk_key][selected]),
    }


def _selected_index(value: float | str) -> int:
    if isinstance(value, str):
        raise TypeError("diagnosis requires a non-root selected threshold")
    matches = np.flatnonzero(np.isclose(DENSE_HSC_GRID, float(value)))
    if len(matches) != 1:
        raise ValueError(f"selected threshold is outside the frozen grid: {value}")
    return int(matches[0])


def _evaluate_case(
    seed: int,
    logits_dir: Path,
    result_row: dict[str, Any],
    model: Any,
    hierarchy: Any,
    device: torch.device,
) -> dict[str, Any]:
    metadata = json.loads((logits_dir / "metadata.json").read_text(encoding="utf-8"))
    if int(metadata["seed"]) != seed:
        raise ValueError(f"seed/logit-cache mismatch: {logits_dir}")
    raw_full = np.load(logits_dir / "target_test_logits.npy", mmap_mode="r")
    mask = np.load(logits_dir / "target_exclude_same_id_mask.npy").astype(bool)
    labels = np.load(logits_dir / "target_test_labels.npy").astype(np.int64)[mask]
    raw_logits = np.asarray(raw_full[mask], dtype=np.float32)
    raw = _softmax(raw_logits)
    transformed = _calibrate_numpy(model, raw_logits, device, batch_size=1024)

    n_adapt = int(result_row["n_adapt"])
    n_cert = int(result_row["n_cert"])
    # The evaluator's frozen partition is deterministic but not contiguous. Recover its
    # test set from the shared helper instead of assuming layout.
    from ptcr.eval_occupancy_ltt import three_way_partition

    _, _, test_idx = three_way_partition(len(labels), n_adapt, n_cert, 0)
    raw_curves = _candidate_curves(hierarchy, raw, labels, test_idx)
    transformed_curves = _candidate_curves(
        hierarchy, transformed, labels, test_idx
    )
    estimands: dict[str, Any] = {}
    for estimand, risk_key in (
        ("offline", "offline_risk"),
        ("prefix", "prefix_risk_max"),
    ):
        raw_index = _selected_index(
            result_row["methods"]["uncalibrated_dense_hsc"][estimand]["deployed"]
        )
        transformed_index = _selected_index(
            result_row["methods"]["sitcal"][estimand]["deployed"]
        )
        estimands[estimand] = {
            **decompose_selected_delta(
                raw_curves["utility"],
                transformed_curves["utility"],
                raw_index,
                transformed_index,
            ),
            "baseline_selected_threshold": float(DENSE_HSC_GRID[raw_index]),
            "sitcal_selected_threshold": float(DENSE_HSC_GRID[transformed_index]),
            "baseline_oracle_test_risk_0_10": _oracle(raw_curves, risk_key),
            "sitcal_oracle_test_risk_0_10": _oracle(transformed_curves, risk_key),
        }
    raw_predictions = raw.argmax(axis=-1)
    transformed_predictions = transformed.argmax(axis=-1)
    return {
        "backbone_seed": seed,
        "posterior": {
            "uncalibrated": _posterior_scores(hierarchy, raw, labels),
            "sitcal": _posterior_scores(hierarchy, transformed, labels),
            "leaf_argmax_disagreement": float(
                (raw_predictions != transformed_predictions).mean()
            ),
        },
        "estimands": estimands,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "mean_leaf_argmax_disagreement": float(
            np.mean([row["posterior"]["leaf_argmax_disagreement"] for row in rows])
        )
    }
    for estimand in ("offline", "prefix"):
        result[estimand] = {
            key: float(np.mean([row["estimands"][estimand][key] for row in rows]))
            for key in (
                "total_delta",
                "posterior_effect_at_baseline_threshold",
                "selection_effect_with_transformed_posterior",
            )
        }
    for metric in ("leaf_accuracy", "leaf_nll", "tree_brier_nonroot"):
        result[f"mean_sitcal_minus_uncalibrated_{metric}"] = float(
            np.mean(
                [
                    row["posterior"]["sitcal"][metric]
                    - row["posterior"]["uncalibrated"][metric]
                    for row in rows
                ]
            )
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True, help="SEED=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cases = _parse_cases(args.case)
    result = json.loads(args.result.read_text(encoding="utf-8"))
    result_rows = {int(row["backbone_seed"]): row for row in result["rows"]}
    if sorted(cases) != sorted(result_rows):
        raise ValueError("diagnostic cases and SITCal result seeds differ")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, hierarchy, _, _ = _load_model(args.artifact, device)
    rows = []
    for position, (seed, path) in enumerate(sorted(cases.items()), start=1):
        row = _evaluate_case(
            seed, path, result_rows[seed], model, hierarchy, device
        )
        rows.append(row)
        print(
            f"[{position}/{len(cases)}] seed={seed} "
            f"argmax_disagree={row['posterior']['leaf_argmax_disagreement']:.4f}",
            flush=True,
        )
    payload = {
        "status": "COMPLETE",
        "method": "SITCal failure decomposition",
        "aggregate": _aggregate(rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
