#!/usr/bin/env python3
"""Summarize the geometry-qualified hazard deployment policy.

Parcels with a valid frozen 10 m inward core use the core-trained hazard policy;
all other parcels use matched-risk full-polygon vanilla HSC.  The target labels
never choose the branch: eligibility was fixed by geometry and minimum core area
before EO extraction.  Deltas for non-core parcels are exactly zero, so the
full-population paired effect is obtained by padding core paired differences with
zeros inside every geographic block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


PRIMARY_RISK = "0.06"
MIN_GAIN = 0.005
MAX_WRONG_DELTA = 0.002
MIN_CORE_COVERAGE = 0.75
BOOTSTRAP_SEED = 20260730


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap(block_values: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = block_values[
        rng.integers(0, len(block_values), size=(2000, len(block_values)))
    ].mean(axis=1)
    return {
        "equal_block_mean": float(block_values.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "n_blocks": int(len(block_values)),
    }


def summarize(full_path: Path, core_path: Path, meta_path: Path) -> dict[str, Any]:
    full_payload = json.loads(full_path.read_text())
    core_payload = json.loads(core_path.read_text())
    full = full_payload["configurations"]["full"]["matched_risk_target"][PRIMARY_RISK]
    core = core_payload["configurations"]["core"]["matched_risk_target"][PRIMARY_RISK]
    full_blocks = full["target_paired_block_differences"]
    core_blocks = core["target_paired_block_differences"]
    if not set(core_blocks).issubset(full_blocks):
        raise AssertionError("core contains a target block absent from full")
    block_aucst, block_wrong = [], []
    total_full = total_core = 0
    weighted_aucst = weighted_wrong = 0.0
    block_rows = {}
    for block in sorted(full_blocks):
        n_full = int(full_blocks[block]["n"])
        core_row = core_blocks.get(block, {"n": 0, "aucst": 0.0, "mean_wrong": 0.0})
        n_core = int(core_row["n"])
        if n_core > n_full:
            raise AssertionError(f"core count exceeds full in block {block}")
        aucst = float(core_row["aucst"]) * n_core / n_full
        wrong = float(core_row["mean_wrong"]) * n_core / n_full
        block_aucst.append(aucst)
        block_wrong.append(wrong)
        total_full += n_full
        total_core += n_core
        weighted_aucst += float(core_row["aucst"]) * n_core
        weighted_wrong += float(core_row["mean_wrong"]) * n_core
        block_rows[block] = {
            "n_full": n_full, "n_core": n_core,
            "aucst_delta_with_zero_fallback": aucst,
            "wrong_delta_with_zero_fallback": wrong,
        }
    aucst_bootstrap = _bootstrap(np.asarray(block_aucst, dtype=np.float64))
    wrong_bootstrap = _bootstrap(np.asarray(block_wrong, dtype=np.float64))
    gain = weighted_aucst / total_full
    wrong = weighted_wrong / total_full
    coverage = total_core / total_full
    checks = {
        "core_policy_selected_on_source": core["source"] == "source_refit_epistemic",
        "core_coverage_at_least_0p75": coverage >= MIN_CORE_COVERAGE,
        "full_population_aucst_gain_at_least_0p005": gain >= MIN_GAIN,
        "full_population_wrong_delta_at_most_0p002": wrong <= MAX_WRONG_DELTA,
        "paired_block_aucst_ci_lower_positive": aucst_bootstrap["ci95_low"] > 0.0,
    }
    return {
        "schema_version": 1,
        "experiment": "geometry-qualified counterfactual hazard veto",
        "policy": {
            "risk_limit": .06,
            "eligible": "frozen 10m inward core with area >= 400m2",
            "eligible_action": "source-refit core counterfactual hazard veto",
            "ineligible_action": "matched-risk full-polygon vanilla HSC",
            "target_label_dependent_routing": False,
        },
        "n_full": total_full, "n_core": total_core, "core_coverage": coverage,
        "aucst_delta": gain, "wrong_delta": wrong,
        "aucst_paired_block_bootstrap": aucst_bootstrap,
        "wrong_paired_block_bootstrap": wrong_bootstrap,
        "block_differences": block_rows,
        "checks": checks,
        "pass": all(checks.values()),
        "external_subset": json.loads(meta_path.read_text()),
        "provenance": [
            {"path": str(path), "sha256": sha256(path)}
            for path in (full_path, core_path, meta_path)
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = summarize(Path(args.full), Path(args.core), Path(args.meta))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    print(json.dumps(run(parser().parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
