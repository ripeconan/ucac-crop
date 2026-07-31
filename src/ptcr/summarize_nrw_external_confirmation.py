#!/usr/bin/env python3
"""Freeze and evaluate the untouched NRW geographic confirmation verdict.

The operating points and thresholds in this file were fixed before reading the
external model outputs: risk .06 for all declared crops and risk .02 for the
source-known taxonomy sensitivity.  Full-polygon and inward-core pipelines must
both pass; no target-dependent fallback to another operating point is allowed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


MIN_AUCST_GAIN = 0.005
MAX_WRONG_DELTA = 0.002
OPERATING_POINTS = {"all": "0.06", "known": "0.02"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_result(path: Path, kind: str, risk: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text())
    if payload.get("scope") != "EXTERNAL_POST_TEMPORAL_DEVELOPMENT":
        raise AssertionError(f"unexpected scope in {path}: {payload.get('scope')}")
    configuration = payload["configurations"][kind]
    row = configuration["matched_risk_target"][risk]
    checks = {
        "learned_policy_selected": row["source"] == "epistemic_dual",
        "aucst_gain_at_least_0p005": row["target_aucst_delta"] >= MIN_AUCST_GAIN,
        "wrong_delta_at_most_0p002": row["target_wrong_delta"] <= MAX_WRONG_DELTA,
        "paired_block_ci_lower_positive":
            row["target_aucst_block_bootstrap"]["ci95_low"] > 0.0,
    }
    summary = {
        "risk_limit": float(risk),
        "source": row["source"],
        "aucst_delta": row["target_aucst_delta"],
        "wrong_delta": row["target_wrong_delta"],
        "aucst_block_ci95": [
            row["target_aucst_block_bootstrap"]["ci95_low"],
            row["target_aucst_block_bootstrap"]["ci95_high"],
        ],
        "n_blocks": row["target_aucst_block_bootstrap"]["n_blocks"],
        "baseline_aucst": row["target_baseline"]["aucst"],
        "method_aucst": row["target_method"]["aucst"],
        "baseline_mean_wrong": row["target_baseline"]["mean_wrong"],
        "method_mean_wrong": row["target_method"]["mean_wrong"],
        "veto_rate": row["target_veto_rate"],
        "checks": checks,
        "pass": all(checks.values()),
    }
    return summary, {"path": str(path), "sha256": sha256(path)}


def run(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "all": {"full": Path(args.full_all), "core": Path(args.core_all)},
        "known": {"full": Path(args.full_known), "core": Path(args.core_known)},
    }
    results: dict[str, Any] = {}
    provenance = []
    for scope, kinds in paths.items():
        risk = OPERATING_POINTS[scope]
        results[scope] = {}
        for kind, path in kinds.items():
            results[scope][kind], source = _read_result(path, kind, risk)
            provenance.append(source)
    meta_path = Path(args.meta)
    meta = json.loads(meta_path.read_text())
    external_pass = all(
        results[scope][kind]["pass"]
        for scope in ("all", "known") for kind in ("full", "core")
    )
    payload = {
        "schema_version": 1,
        "experiment": "untouched NRW geographic confirmation",
        "frozen_before_result": {
            "all_operating_risk": 0.06,
            "known_operating_risk": 0.02,
            "min_aucst_gain": MIN_AUCST_GAIN,
            "max_wrong_delta": MAX_WRONG_DELTA,
            "require_full_and_core": True,
            "require_positive_paired_block_ci_lower": True,
        },
        "external_subset": meta,
        "results": results,
        "verdict": (
            "EXTERNAL_GEOGRAPHIC_CONFIRMATION_PASS"
            if external_pass else "EXTERNAL_GEOGRAPHIC_CONFIRMATION_FAIL"
        ),
        "provenance": provenance + [{"path": str(meta_path), "sha256": sha256(meta_path)}],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-all", required=True)
    ap.add_argument("--core-all", required=True)
    ap.add_argument("--full-known", required=True)
    ap.add_argument("--core-known", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    print(json.dumps(run(parser().parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
