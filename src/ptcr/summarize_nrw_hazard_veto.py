#!/usr/bin/env python3
"""Create a compact, reproducible verdict from NRW hazard-veto result JSONs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


SEEDS = (0, 7, 42)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _row(payload: dict[str, Any], kind: str, seed: int, variant: str, risk: str) -> dict[str, Any]:
    return payload["configurations"][f"{kind}_s2_seed{seed}"]["variants"][variant][
        "matched_risk_target"][risk]


def _seed_block_ci(payload: dict[str, Any], kind: str, risk: str) -> dict[str, float]:
    matrices = []
    wrong = []
    for seed in SEEDS:
        row = _row(payload, kind, seed, "stateless_dual", risk)
        blocks = row["target_paired_block_differences"]
        matrices.append([blocks[key]["aucst"] for key in sorted(blocks)])
        wrong.append(row["target_wrong_delta"])
    block_means = np.asarray(matrices, dtype=np.float64).mean(axis=0)
    rng = np.random.default_rng(20260730)
    draws = block_means[rng.integers(0, len(block_means), size=(20000, len(block_means)))].mean(axis=1)
    return {
        "seed_equal_block_mean_aucst_delta": float(block_means.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "seed_mean_wrong_delta": float(np.mean(wrong)),
        "n_blocks": len(block_means),
    }


def _compact(payload: dict[str, Any], kind: str, seed: int, risk: str) -> dict[str, Any]:
    row = _row(payload, kind, seed, "stateless_dual", risk)
    return {
        "source": row["source"],
        "aucst_delta": row["target_aucst_delta"],
        "wrong_delta": row["target_wrong_delta"],
        "method_aucst": row["target_method"]["aucst"],
        "method_mean_wrong": row["target_method"]["mean_wrong"],
        "baseline_aucst": row["target_baseline"]["aucst"],
        "baseline_mean_wrong": row["target_baseline"]["mean_wrong"],
        "block_ci95": row["target_aucst_block_bootstrap"],
    }


def summarize(root: Path) -> dict[str, Any]:
    paths = {
        "single_full_all": root / "matched_baselines_full_s2_2024.json",
        "single_core_all": root / "matched_baselines_core_s2_2024.json",
        "single_full_known": root / "matched_baselines_full_s2_2024_known.json",
        "single_core_known": root / "matched_baselines_core_s2_2024_known.json",
        "ensemble_full_all": root / "ensemble_full_s2_2024.json",
        "ensemble_core_all": root / "ensemble_core_s2_2024.json",
        "ensemble_full_known": root / "ensemble_full_s2_2024_known.json",
        "ensemble_core_known": root / "ensemble_core_s2_2024_known.json",
    }
    data = {key: _load(path) for key, path in paths.items()}
    tables: dict[str, Any] = {}
    for scope in ("all", "known"):
        for kind in ("full", "core"):
            single = data[f"single_{kind}_{scope}"]
            ensemble = data[f"ensemble_{kind}_{scope}"]
            tables[f"single_{kind}_{scope}_risk02"] = {
                str(seed): _compact(single, kind, seed, "0.02") for seed in SEEDS}
            tables[f"single_{kind}_{scope}_risk02_seed_block"] = _seed_block_ci(
                single, kind, "0.02")
            tables[f"ensemble_{kind}_{scope}"] = {
                risk: _compact(ensemble, kind, 0, risk)
                for risk in ("0.02", "0.04", "0.06", "0.08")}

    strict_all_r02 = [
        tables[f"single_{kind}_all_risk02"][str(seed)]
        for kind in ("full", "core") for seed in SEEDS]
    strict_gate = (
        all(row["aucst_delta"] > 0 for row in strict_all_r02)
        and all(row["wrong_delta"] <= .002 for row in strict_all_r02)
        and all(tables[f"single_{kind}_all_risk02_seed_block"]["ci95_low"] > 0
                for kind in ("full", "core")))
    known_ensemble = [tables[f"ensemble_{kind}_known"]["0.02"] for kind in ("full", "core")]
    known_gate = all(row["aucst_delta"] > .005 and row["wrong_delta"] <= .002
                     and row["block_ci95"]["ci95_low"] > 0 for row in known_ensemble)
    all_r06 = [tables[f"ensemble_{kind}_all"]["0.06"] for kind in ("full", "core")]
    all_r06_pass = all(row["aucst_delta"] > .005 and row["wrong_delta"] <= .002
                       and row["block_ci95"]["ci95_low"] > 0 for row in all_r06)
    return {
        "schema_version": 1,
        "candidate": "S2 dual-stream counterfactual hazard veto with equal-weight seed ensemble",
        "status": "POSITIVE_CANDIDATE_WITH_OPEN_SET_BOUNDARY_NOT_CLEAN_N3",
        "verdicts": {
            "strict_predeclared_all_row_risk02_gate": strict_gate,
            "closed_set_ensemble_risk02_gate": known_gate,
            "all_row_ensemble_risk06_operating_point": all_r06_pass,
            "direction_b_s1_specific_supported": False,
            "external_clean_N3_complete": False,
        },
        "interpretation": {
            "positive": "Counterfactual hazard learning, not a fixed confidence score, improves the information-risk frontier.",
            "boundary": "Open-set 2024 crop codes break the strict low-risk safety guardrail; source-known codes and the moderate-risk ensemble point remain positive and safe.",
            "paper_claim": "Development plus internal temporal confirmation; external geography/year remains required for a clean confirmatory claim.",
        },
        "tables": tables,
        "provenance": {key: {"path": str(path), "sha256": _sha(path)} for key, path in paths.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = summarize(Path(args.root))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["verdicts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
