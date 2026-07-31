"""Summarize a Direction A N0a actionability probe result into a gate verdict.

Reads the ``n0a_result.json`` written by ``actionability_probe.run_n0a`` and
emits a compact ``gate_verdict.json`` plus a human-readable markdown table.  The
summarizer only reformats; it never recomputes metrics or touches 2023 data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 5) -> str:
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def build_gate_verdict(result: dict[str, Any]) -> dict[str, Any]:
    gate = result["gate"]
    return {
        "experiment": result["experiment"],
        "claim_status": result["claim_status"],
        "decision_branch": gate["decision_branch"],
        "n0a_pass": gate["n0a_pass"],
        "paused_at_n3_data_gate": gate["paused_at_n3_data_gate"],
        "G6_n3_data": gate["G6_n3_data"],
        "gate": {
            "G1_oracle": gate["G1_oracle"],
            "G2_learnability": gate["G2_learnability"],
            "G3_safety": gate["G3_safety"],
            "G4_stability": gate["G4_stability"],
            "G5_timing": gate["G5_timing"],
        },
        "key_numbers": {
            "theta_oracle": result["theta_oracle"],
            "release_threshold": result["release_threshold"],
            "release_reason": result["release_reason"],
            "oracle_aucst_delta": result["oracle_deltas"]["aucst_delta"],
            "oracle_wrong_delta": result["oracle_deltas"]["wrong_delta"],
            "probe_aucst_delta": result["probe_deltas"]["aucst_delta"],
            "oracle_recovery_fraction": result["oracle_recovery_fraction"],
            "early_gain_fraction": result["early_gain_fraction"],
            "oof_auc": result["oof_auc"],
            "oof_auprc": result["oof_auprc"],
            "oof_prevalence": result["oof_prevalence"],
            "stable_false_release_rate": result["stable_false_release_rate"],
            "bootstrap_oracle_aucst_delta_ci": result["bootstrap_ci"]["oracle_aucst_delta"],
            "bootstrap_probe_aucst_delta_ci": result["bootstrap_ci"]["probe_aucst_delta"],
        },
        "provenance": result["provenance"],
    }


def build_markdown(result: dict[str, Any]) -> str:
    gate = result["gate"]
    verdict = build_gate_verdict(result)
    lines: list[str] = []
    lines.append("# Direction A N0a actionability probe — gate verdict\n")
    lines.append(f"- decision_branch: **{gate['decision_branch']}**")
    lines.append(f"- n0a_pass: {gate['n0a_pass']}  |  G6 N3 data: {gate['G6_n3_data']}\n")
    lines.append("## Frozen gates (N0a, seed6)")
    lines.append("| gate | status |")
    lines.append("|---|---|")
    for name in ("G1_oracle", "G2_learnability", "G3_safety", "G5_timing"):
        lines.append(f"| {name} | {_fmt(gate[name])} |")
    lines.append(f"| G4_stability | {gate['G4_stability']} |")
    lines.append(f"| G6_n3_data | {gate['G6_n3_data']} |\n")
    lines.append("## Key numbers (evaluation, single seed)")
    lines.append("| metric | value |")
    lines.append("|---|---:|")
    kn = verdict["key_numbers"]
    rows = [
        ("theta_oracle", kn["theta_oracle"]),
        ("release_threshold", kn["release_threshold"]),
        ("oracle ΔAUCST", kn["oracle_aucst_delta"]),
        ("oracle Δwrong", kn["oracle_wrong_delta"]),
        ("probe ΔAUCST", kn["probe_aucst_delta"]),
        ("oracle_recovery_fraction", kn["oracle_recovery_fraction"]),
        ("early_gain_fraction", kn["early_gain_fraction"]),
        ("oof_auc (AUROC)", kn["oof_auc"]),
        ("oof_auprc", kn["oof_auprc"]),
        ("oof_prevalence", kn["oof_prevalence"]),
        ("stable_false_release_rate", kn["stable_false_release_rate"]),
    ]
    for name, value in rows:
        lines.append(f"| {name} | {_fmt(value)} |")
    ci_o = kn["bootstrap_oracle_aucst_delta_ci"]
    ci_p = kn["bootstrap_probe_aucst_delta_ci"]
    lines.append(f"| oracle ΔAUCST bootstrap CI | [{ci_o['ci95_low']:.5f}, {ci_o['ci95_high']:.5f}] |")
    lines.append(f"| probe ΔAUCST bootstrap CI | [{ci_p['ci95_low']:.5f}, {ci_p['ci95_high']:.5f}] |\n")
    lines.append("## Stratified ΔAUCST (evaluation)")
    lines.append("| stratum | n | oracle ΔAUCST | probe ΔAUCST |")
    lines.append("|---|---:|---:|---:|")
    for name, entry in result.get("stratified_deltas", {}).items():
        lines.append(
            f"| {name} | {entry['n']} | {entry['oracle_aucst_delta']:.5f} | "
            f"{entry['probe_aucst_delta']:.5f} |"
        )
    lines.append("")
    lines.append("## Provenance")
    for key, value in result["provenance"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True, help="n0a_result.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    verdict = build_gate_verdict(result)
    (args.output_dir / "gate_verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )
    (args.output_dir / "gate_verdict.md").write_text(build_markdown(result), encoding="utf-8")
    print(json.dumps({
        "decision_branch": verdict["decision_branch"],
        "n0a_pass": verdict["n0a_pass"],
        "gate": verdict["gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
