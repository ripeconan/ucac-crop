"""Summarize the frozen CatCrops history x risk-limit mechanism factorial."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from ptcr.summarize_catcrops_risk_margin_confirm import _load_result, _metrics

CELL_KEYS = (
    "current_risk080",
    "current_risk078",
    "two_year_risk080",
    "two_year_risk078",
)


def _subtract(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    if left.keys() != right.keys():
        raise ValueError("factorial cells expose different metrics")
    return {name: left[name] - right[name] for name in left}


def _factorial_contrasts(cells: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    if set(cells) != set(CELL_KEYS):
        raise ValueError("factorial needs exactly four cells")
    history_at_080 = _subtract(cells["two_year_risk080"], cells["current_risk080"])
    history_at_078 = _subtract(cells["two_year_risk078"], cells["current_risk078"])
    margin_current = _subtract(cells["current_risk078"], cells["current_risk080"])
    margin_two_year = _subtract(cells["two_year_risk078"], cells["two_year_risk080"])
    interaction = _subtract(margin_two_year, margin_current)
    return {
        "history_effect_at_risk080": history_at_080,
        "history_effect_at_risk078": history_at_078,
        "risk_margin_effect_current": margin_current,
        "risk_margin_effect_two_year": margin_two_year,
        "history_x_margin_interaction": interaction,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) < 2:
        raise ValueError("at least two paired seeds are required")
    contrast_names = tuple(rows[0]["contrasts"])
    metric_names = tuple(rows[0]["contrasts"][contrast_names[0]])
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for contrast in contrast_names:
        summary[contrast] = {}
        for metric in metric_names:
            values = [float(row["contrasts"][contrast][metric]) for row in rows]
            summary[contrast][metric] = {
                "mean": statistics.fmean(values),
                "sample_sd": statistics.stdev(values),
                "min": min(values),
                "max": max(values),
            }
    attribution = {
        "history_passes_at_risk080": (
            summary["history_effect_at_risk080"]["aucst"]["mean"] >= 0.01
            and summary["history_effect_at_risk080"]["wrong_branch_advantage"]["mean"]
            <= -0.01
        ),
        "history_passes_at_risk078": (
            summary["history_effect_at_risk078"]["aucst"]["mean"] >= 0.01
            and summary["history_effect_at_risk078"]["wrong_branch_advantage"]["mean"]
            <= -0.01
        ),
    }
    attribution["history_is_primary_effect"] = all(attribution.values())
    return {"contrast_summary": summary, "frozen_attribution": attribution}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--confirm-tag", default="20260728c")
    parser.add_argument("--factorial-tag", default="20260728f")
    parser.add_argument("--seeds", default="0,7,42")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite factorial summary: {args.output}")

    seeds = [int(value) for value in args.seeds.split(",")]
    rows = []
    heldout_hashes: set[str] = set()
    for seed in seeds:
        paths = {
            "current_risk080": args.runs_root
            / (
                "cat_positive_context_transformer_current_year_static_s2_"
                f"seed{seed}_risk080_{args.confirm_tag}"
            ),
            "current_risk078": args.runs_root
            / (
                "cat_positive_context_transformer_current_year_static_s2_"
                f"seed{seed}_risk078_{args.factorial_tag}"
            ),
            "two_year_risk080": args.runs_root
            / (
                "cat_positive_context_transformer_two_year_static_s2_"
                f"seed{seed}_risk080_{args.factorial_tag}"
            ),
            "two_year_risk078": args.runs_root
            / (
                "cat_positive_context_transformer_two_year_static_s2_"
                f"seed{seed}_risk078_{args.confirm_tag}"
            ),
        }
        cells = {}
        thresholds = {}
        best_epochs = {}
        for name, run_dir in paths.items():
            if not (run_dir / "_SUCCESS").is_file():
                raise FileNotFoundError(f"incomplete factorial cell: {run_dir}")
            result = _load_result(run_dir / "development_result.json")
            heldout_hashes.add(result["provenance"]["heldout_source_indices_sha256"])
            cells[name] = _metrics(result)
            thresholds[name] = float(
                result["heldout_source_evaluation"]["hsc"]["threshold"]
            )
            best_epochs[name] = int(result["best_epoch"])
        rows.append(
            {
                "seed": seed,
                "cells": cells,
                "thresholds": thresholds,
                "best_epochs": best_epochs,
                "contrasts": _factorial_contrasts(cells),
            }
        )
    if len(heldout_hashes) != 1:
        raise ValueError("factorial cells did not use one heldout parcel set")

    result = {
        "analysis": "source-only history x risk-limit mechanism factorial",
        "seeds": seeds,
        "rows": rows,
        **summarize_rows(rows),
        "provenance": {
            "target_data_read": False,
            "heldout_source_indices_sha256": next(iter(heldout_hashes)),
            "confirm_tag": args.confirm_tag,
            "factorial_tag": args.factorial_tag,
            "interpretation_frozen_before_new_cells": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
