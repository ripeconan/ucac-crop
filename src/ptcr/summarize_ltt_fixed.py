"""Audit and summarize the 3-seed x 9-region fixed-split A'-LTT results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_REGIONS = (
    "LV007",
    "LV003",
    "LV005",
    "LV008",
    "LV009",
    "EE001",
    "EE004",
    "EE008",
    "EE009",
)
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_FILENAME = "ap_ltt_fixed_split0.json"
EXPECTED_N_CAL = {"LV": 5000, "EE": 2000}
HEX_RE = re.compile(r"^[0-9a-f]+$")


class AuditError(ValueError):
    """Raised when fixed-split results do not satisfy the frozen protocol."""


def _model_seed(value: Any) -> int:
    text = str(value).lower().removeprefix("seed")
    try:
        return int(text)
    except ValueError as exc:
        raise AuditError(f"invalid model_seed: {value!r}") from exc


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(f"{field} must be numeric, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise AuditError(f"{field} is not finite: {value!r}")
    return value


def _bounded(value: Any, field: str, low: float, high: float) -> float:
    value = _finite_number(value, field)
    if not low <= value <= high:
        raise AuditError(f"{field}={value} is outside [{low}, {high}]")
    return value


def _hash(value: Any, field: str, length: int) -> str:
    if not isinstance(value, str) or len(value) != length or HEX_RE.fullmatch(value) is None:
        raise AuditError(f"{field} must be a {length}-character lowercase hex digest")
    return value


def _is_fallback(value: Any) -> bool:
    return value == "ROOT_fallback"


def discover_result_paths(
    runs_root: Path, filename: str = DEFAULT_FILENAME
) -> list[Path]:
    """Find fixed result files without assuming seed0/seed1 naming conventions."""
    if not runs_root.is_dir():
        raise AuditError(f"runs root does not exist: {runs_root}")
    return sorted(runs_root.rglob(filename))


def _load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read result {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AuditError(f"result is not a JSON object: {path}")
    return payload


def audit_results(
    paths: Iterable[Path],
    expected_regions: Iterable[str] = DEFAULT_REGIONS,
    expected_seeds: Iterable[int] = DEFAULT_SEEDS,
    *,
    split_seed: int = 0,
    population_mode: str = "source_supported",
    risk_bound: str = "iid_hoeffding",
    allow_legacy_missing_risk_bound: bool = False,
) -> list[dict[str, Any]]:
    """Validate completeness, provenance, metrics, and recomputed GO fields."""
    regions = tuple(region.upper() for region in expected_regions)
    seeds = tuple(int(seed) for seed in expected_seeds)
    expected_keys = {(region, seed) for region in regions for seed in seeds}
    found: dict[tuple[str, int], tuple[Path, dict[str, Any]]] = {}

    for path in paths:
        result = _load(path)
        region = str(result.get("region", "")).upper()
        provenance = result.get("provenance")
        if not isinstance(provenance, dict):
            raise AuditError(f"missing provenance object: {path}")
        seed = _model_seed(provenance.get("model_seed"))
        key = (region, seed)
        if key in found:
            raise AuditError(f"duplicate result for {region} seed{seed}: {found[key][0]} and {path}")
        found[key] = (path, result)

    missing = sorted(expected_keys - found.keys())
    extra = sorted(found.keys() - expected_keys)
    if missing or extra:
        raise AuditError(f"result matrix mismatch; missing={missing}, extra={extra}")

    rows: list[dict[str, Any]] = []
    region_hashes: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    region_checkpoints: dict[str, set[str]] = defaultdict(set)
    evaluator_hashes: set[str] = set()

    for region, seed in sorted(expected_keys):
        path, result = found[(region, seed)]
        provenance = result["provenance"]
        if provenance.get("split_seed") != split_seed:
            raise AuditError(f"{region} seed{seed}: split_seed is not {split_seed}")
        if provenance.get("population_mode") != population_mode:
            raise AuditError(
                f"{region} seed{seed}: population_mode={provenance.get('population_mode')!r}"
            )
        split_mode = provenance.get("split_mode")
        if split_mode != "random_parcel_development; spatial_robustness_pending":
            raise AuditError(f"{region} seed{seed}: unexpected split_mode={split_mode!r}")

        cal_hash = _hash(provenance.get("cal_parcel_ids_hash"), "cal hash", 64)
        test_hash = _hash(provenance.get("test_parcel_ids_hash"), "test hash", 64)
        split_hash = _hash(provenance.get("split_file_hash"), "split file hash", 16)
        checkpoint_hash = _hash(provenance.get("checkpoint_hash"), "checkpoint hash", 16)
        candidate_cache_hash = _hash(
            provenance.get("candidate_cache_hash"), "candidate cache hash", 16
        )
        evaluator_hashes.add(
            _hash(provenance.get("evaluator_source_hash"), "evaluator source hash", 16)
        )
        region_hashes[region].add((cal_hash, test_hash, split_hash, population_mode))
        if checkpoint_hash in region_checkpoints[region]:
            raise AuditError(f"{region}: duplicate checkpoint hash {checkpoint_hash}")
        region_checkpoints[region].add(checkpoint_hash)

        n_cal = int(result.get("n_cal", -1))
        prefix = region[:2]
        expected_n_cal = EXPECTED_N_CAL.get(prefix)
        if expected_n_cal is not None and n_cal != expected_n_cal:
            raise AuditError(f"{region} seed{seed}: n_cal={n_cal}, expected {expected_n_cal}")
        if provenance.get("n_cal_parcel_ids") != n_cal:
            raise AuditError(f"{region} seed{seed}: calibration count/provenance mismatch")
        n_test = int(result.get("n_test_evaluated", -1))
        if provenance.get("n_test_parcel_ids") != n_test or n_test <= 0:
            raise AuditError(f"{region} seed{seed}: test count/provenance mismatch")

        population = result.get("population")
        if not isinstance(population, dict) or population.get("mode") != population_mode:
            raise AuditError(f"{region} seed{seed}: missing or mismatched population block")
        n_total = int(population.get("n_target_total", -1))
        n_eligible = int(population.get("n_target_eligible", -1))
        n_excluded = int(population.get("n_target_excluded", -1))
        if n_total != n_eligible + n_excluded or n_eligible != n_cal + n_test:
            raise AuditError(f"{region} seed{seed}: inconsistent population counts")
        if population_mode == "source_supported" and result.get("n_test_source_supported") != n_test:
            raise AuditError(f"{region} seed{seed}: closed-set test contains unsupported parcels")

        protocol = result.get("protocol")
        if not isinstance(protocol, dict):
            raise AuditError(f"{region} seed{seed}: missing protocol block")
        if protocol.get("risk_loss") != "mean_cutoff_wrong_branch":
            raise AuditError(f"{region} seed{seed}: unexpected risk loss")
        reported_risk_bound = protocol.get("risk_bound")
        risk_bound_inferred = (
            reported_risk_bound is None
            and allow_legacy_missing_risk_bound
            and risk_bound == "iid_hoeffding"
        )
        if reported_risk_bound != risk_bound and not risk_bound_inferred:
            raise AuditError(
                f"{region} seed{seed}: risk_bound={reported_risk_bound!r}, "
                f"expected {risk_bound!r}"
            )
        if protocol.get("bootstrap_replicates") != 2000 or protocol.get("bootstrap_seed") != 1:
            raise AuditError(f"{region} seed{seed}: unexpected bootstrap protocol")
        if len(protocol.get("policy_bias_grid", [])) != 21:
            raise AuditError(f"{region} seed{seed}: unexpected policy candidate grid")
        if len(protocol.get("hsc_theta_grid", [])) != 19:
            raise AuditError(f"{region} seed{seed}: unexpected HSC candidate grid")

        rho = _bounded(result.get("rho"), "rho", 0.0, 1.0)
        _bounded(result.get("delta"), "delta", 0.0, 1.0)
        policy = result.get("policy")
        hsc = result.get("hsc")
        go = result.get("go_ap")
        if not all(isinstance(item, dict) for item in (policy, hsc, go)):
            raise AuditError(f"{region} seed{seed}: missing policy/hsc/go object")

        policy_fallback = _is_fallback(policy.get("sel_bias"))
        hsc_fallback = _is_fallback(hsc.get("sel_theta"))
        policy_aucst = _bounded(policy.get("test_aucst"), "policy.test_aucst", 0.0, 1.0)
        policy_wrong = _bounded(policy.get("test_wrong"), "policy.test_wrong", 0.0, 1.0)
        hsc_aucst = _bounded(hsc.get("test_aucst"), "hsc.test_aucst", 0.0, 1.0)
        hsc_wrong = _bounded(hsc.get("test_wrong"), "hsc.test_wrong", 0.0, 1.0)
        if int(policy.get("cal_certified_count", -1)) < 0:
            raise AuditError(f"{region} seed{seed}: invalid policy certified count")
        if int(hsc.get("cal_certified_count", -1)) < 0:
            raise AuditError(f"{region} seed{seed}: invalid HSC certified count")

        delta_aucst = result.get("delta_aucst_mean")
        ci = result.get("delta_aucst_ci95")
        if policy_fallback or hsc_fallback:
            if delta_aucst is not None or ci != [None, None]:
                raise AuditError(f"{region} seed{seed}: fallback delta fields are inconsistent")
            delta_value = None
            ci_low = ci_high = None
        else:
            delta_value = _bounded(delta_aucst, "delta_aucst_mean", -1.0, 1.0)
            if not isinstance(ci, list) or len(ci) != 2:
                raise AuditError(f"{region} seed{seed}: malformed delta CI")
            ci_low = _bounded(ci[0], "delta CI lower", -1.0, 1.0)
            ci_high = _bounded(ci[1], "delta CI upper", -1.0, 1.0)
            if ci_low > ci_high:
                raise AuditError(f"{region} seed{seed}: reversed delta CI")
            if not math.isclose(delta_value, policy_aucst - hsc_aucst, abs_tol=1e-8):
                raise AuditError(f"{region} seed{seed}: reported delta does not match means")

        recomputed_go = {
            "policy_test_risk_le_rho": (not policy_fallback and policy_wrong <= rho + 1e-9),
            "delta_aucst_mean_ge_0p01": (delta_value is not None and delta_value >= 0.01),
            "delta_aucst_ci_lo_gt_0": (ci_low is not None and ci_low > 0),
        }
        for field, value in recomputed_go.items():
            if go.get(field) is not value:
                raise AuditError(
                    f"{region} seed{seed}: {field}={go.get(field)!r}, recomputed={value}"
                )

        rows.append(
            {
                "region": region,
                "domain": prefix,
                "model_seed": seed,
                "split_seed": split_seed,
                "population_mode": population_mode,
                "risk_bound": risk_bound,
                "risk_bound_inferred_from_legacy_evaluator": risk_bound_inferred,
                "n_cal": n_cal,
                "n_test": n_test,
                "n_target_excluded": n_excluded,
                "policy_root_fallback": policy_fallback,
                "policy_test_aucst": policy_aucst,
                "policy_test_wrong": policy_wrong,
                "policy_certified_count": int(policy["cal_certified_count"]),
                "hsc_root_fallback": hsc_fallback,
                "hsc_test_aucst": hsc_aucst,
                "hsc_test_wrong": hsc_wrong,
                "hsc_certified_count": int(hsc["cal_certified_count"]),
                "delta_aucst": delta_value,
                "delta_aucst_ci_low": ci_low,
                "delta_aucst_ci_high": ci_high,
                "go_all": all(recomputed_go.values()),
                "cal_parcel_ids_hash": cal_hash,
                "test_parcel_ids_hash": test_hash,
                "split_file_hash": split_hash,
                "checkpoint_hash": checkpoint_hash,
                "candidate_cache_hash": candidate_cache_hash,
                "source_file": str(path),
            }
        )

    for region in regions:
        if len(region_hashes[region]) != 1:
            raise AuditError(f"{region}: model seeds do not share one cal/test/split definition")
        if len(region_checkpoints[region]) != len(seeds):
            raise AuditError(f"{region}: checkpoint hashes are not unique across model seeds")
    if len(evaluator_hashes) != 1:
        raise AuditError("fixed result matrix mixes evaluator source versions")
    return rows


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Create region summaries and equal-region macro estimates per seed."""
    by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_region[row["region"]].append(row)

    region_summary: dict[str, Any] = {}
    for region, group in sorted(by_region.items()):
        deltas = [row["delta_aucst"] for row in group if row["delta_aucst"] is not None]
        region_summary[region] = {
            "n_seeds": len(group),
            "policy_test_aucst": _stats([row["policy_test_aucst"] for row in group]),
            "policy_test_wrong": _stats([row["policy_test_wrong"] for row in group]),
            "hsc_test_aucst": _stats([row["hsc_test_aucst"] for row in group]),
            "hsc_test_wrong": _stats([row["hsc_test_wrong"] for row in group]),
            "delta_aucst": _stats(deltas) if deltas else None,
            "go_all_count": sum(row["go_all"] for row in group),
            "policy_root_fallback_count": sum(row["policy_root_fallback"] for row in group),
            "hsc_root_fallback_count": sum(row["hsc_root_fallback"] for row in group),
        }

    seed_macro: list[dict[str, Any]] = []
    for seed in sorted({row["model_seed"] for row in rows}):
        seed_rows = [row for row in rows if row["model_seed"] == seed]
        for domain in ("LV", "EE", "ALL"):
            group = seed_rows if domain == "ALL" else [row for row in seed_rows if row["domain"] == domain]
            deltas = [row["delta_aucst"] for row in group if row["delta_aucst"] is not None]
            seed_macro.append(
                {
                    "model_seed": seed,
                    "domain": domain,
                    "n_regions": len(group),
                    "policy_test_aucst_macro": statistics.fmean(
                        row["policy_test_aucst"] for row in group
                    ),
                    "policy_test_wrong_macro": statistics.fmean(
                        row["policy_test_wrong"] for row in group
                    ),
                    "hsc_test_aucst_macro": statistics.fmean(
                        row["hsc_test_aucst"] for row in group
                    ),
                    "hsc_test_wrong_macro": statistics.fmean(
                        row["hsc_test_wrong"] for row in group
                    ),
                    "delta_aucst_macro": statistics.fmean(deltas) if deltas else None,
                    "go_all_count": sum(row["go_all"] for row in group),
                }
            )

    across_seed_macro: dict[str, Any] = {}
    for domain in ("LV", "EE", "ALL"):
        values = [
            row["delta_aucst_macro"]
            for row in seed_macro
            if row["domain"] == domain and row["delta_aucst_macro"] is not None
        ]
        across_seed_macro[domain] = _stats(values) if values else None

    return {
        "audit": {
            "status": "PASS",
            "n_results": len(rows),
            "n_regions": len(by_region),
            "n_seeds": len({row["model_seed"] for row in rows}),
            "go_all_count": sum(row["go_all"] for row in rows),
            "policy_root_fallback_count": sum(row["policy_root_fallback"] for row in rows),
            "hsc_root_fallback_count": sum(row["hsc_root_fallback"] for row in rows),
        },
        "rows": rows,
        "region_summary": region_summary,
        "seed_macro_equal_region": seed_macro,
        "across_seed_macro_delta_aucst": across_seed_macro,
    }


def write_outputs(summary: dict[str, Any], output_json: Path, output_csv: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = summary["rows"]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(summary: dict[str, Any]) -> str:
    """Render an auditable working table for the manuscript/status documents."""
    audit = summary["audit"]
    first_row = summary["rows"][0]
    lines = [
        "# A'-LTT fixed-split result summary",
        "",
        f"- Audit: **{audit['status']}** ({audit['n_results']} results)",
        f"- Population: `{first_row['population_mode']}`",
        f"- Risk bound: `{first_row['risk_bound']}`",
        f"- Full GO cells: {audit['go_all_count']}/{audit['n_results']}",
        (
            f"- Policy/HSC ROOT fallbacks: {audit['policy_root_fallback_count']}/"
            f"{audit['hsc_root_fallback_count']}"
        ),
        "",
        "| Region | Policy AUCST | Policy wrong | HSC AUCST | HSC wrong | Delta AUCST | GO seeds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def mean_sd(block: dict[str, float] | None) -> str:
        if block is None:
            return "NA"
        return f"{block['mean']:.4f} +/- {block['sample_sd']:.4f}"

    for region, row in summary["region_summary"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    region,
                    mean_sd(row["policy_test_aucst"]),
                    mean_sd(row["policy_test_wrong"]),
                    mean_sd(row["hsc_test_aucst"]),
                    mean_sd(row["hsc_test_wrong"]),
                    mean_sd(row["delta_aucst"]),
                    f"{row['go_all_count']}/{row['n_seeds']}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Equal-region macro by model seed",
            "",
            "| Seed | Domain | Regions | Policy wrong | HSC wrong | Delta AUCST | GO regions |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["seed_macro_equal_region"]:
        delta = row["delta_aucst_macro"]
        lines.append(
            f"| {row['model_seed']} | {row['domain']} | {row['n_regions']} | "
            f"{row['policy_test_wrong_macro']:.4f} | {row['hsc_test_wrong_macro']:.4f} | "
            f"{delta:.4f} | {row['go_all_count']} |"
            if delta is not None
            else f"| {row['model_seed']} | {row['domain']} | {row['n_regions']} | "
            f"{row['policy_test_wrong_macro']:.4f} | {row['hsc_test_wrong_macro']:.4f} | "
            f"NA | {row['go_all_count']} |"
        )
    lines.extend(
        [
            "",
            "> Working table generated from machine-audited JSON. It is development/validation evidence,",
            "> not a clean confirmatory claim. Ordinary parcel-bootstrap CIs are not spatial CIs.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, default=None)
    parser.add_argument("--regions", nargs="+", default=list(DEFAULT_REGIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--population-mode",
        choices=("source_supported", "all_target"),
        default="source_supported",
    )
    parser.add_argument(
        "--risk-bound",
        choices=("iid_hoeffding", "finite_population_serfling_remaining"),
        default="iid_hoeffding",
    )
    parser.add_argument(
        "--allow-legacy-missing-risk-bound",
        action="store_true",
        help=(
            "accept old IID evaluator outputs that omitted protocol.risk_bound; "
            "the inference is recorded in every summary row"
        ),
    )
    args = parser.parse_args()

    paths = discover_result_paths(args.runs_root, args.filename)
    rows = audit_results(
        paths,
        args.regions,
        args.seeds,
        population_mode=args.population_mode,
        risk_bound=args.risk_bound,
        allow_legacy_missing_risk_bound=args.allow_legacy_missing_risk_bound,
    )
    summary = summarize_rows(rows)
    write_outputs(summary, args.output_json, args.output_csv)
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(render_markdown(summary), encoding="utf-8")
    audit = summary["audit"]
    print(
        f"LTT_FIXED_AUDIT_PASS results={audit['n_results']} "
        f"go={audit['go_all_count']}/{audit['n_results']} "
        f"policy_fallback={audit['policy_root_fallback_count']} "
        f"hsc_fallback={audit['hsc_root_fallback_count']}"
    )
    for domain, stats in summary["across_seed_macro_delta_aucst"].items():
        if stats is not None:
            print(
                f"{domain} equal-region macro delta AUCST across seeds: "
                f"{stats['mean']:.6f} +/- {stats['sample_sd']:.6f} "
                f"[{stats['min']:.6f}, {stats['max']:.6f}]"
            )


if __name__ == "__main__":
    main()
