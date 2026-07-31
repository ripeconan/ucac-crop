import json
from pathlib import Path

import pytest

from ptcr.summarize_ltt_fixed import (
    AuditError,
    audit_results,
    render_markdown,
    summarize_rows,
)


def _write_result(root: Path, region: str, seed: int, *, cal_hash: str | None = None) -> Path:
    n_cal = 5000 if region.startswith("LV") else 2000
    n_test = 100
    delta = 0.02 + seed * 0.001
    policy_aucst = 0.50 + seed * 0.001
    hsc_aucst = policy_aucst - delta
    result = {
        "step": "ap_LTT_HP",
        "region": region,
        "n_cal": n_cal,
        "n_test_source_supported": n_test,
        "n_test_evaluated": n_test,
        "rho": 0.10,
        "delta": 0.05,
        "population": {
            "mode": "source_supported",
            "n_target_total": n_cal + n_test + 3,
            "n_target_eligible": n_cal + n_test,
            "n_target_excluded": 3,
            "target_only_hcats": ["novel"],
        },
        "provenance": {
            "model_seed": str(seed),
            "split_seed": 0,
            "cal_parcel_ids_hash": cal_hash or "a" * 64,
            "test_parcel_ids_hash": "b" * 64,
            "n_cal_parcel_ids": n_cal,
            "n_test_parcel_ids": n_test,
            "split_file_hash": "c" * 16,
            "checkpoint_hash": f"{seed + 1:016x}",
            "evaluator_source_hash": "e" * 16,
            "candidate_cache_hash": f"{seed + 10:016x}",
            "split_mode": "random_parcel_development; spatial_robustness_pending",
            "population_mode": "source_supported",
        },
        "protocol": {
            "risk_loss": "mean_cutoff_wrong_branch",
            "risk_bound": "iid_hoeffding",
            "policy_bias_grid": list(range(21)),
            "hsc_theta_grid": [0.05 * value for value in range(1, 20)],
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 1,
        },
        "policy": {
            "sel_bias": 2.0,
            "cal_R": 0.05,
            "cal_certified_count": 3,
            "test_aucst": policy_aucst,
            "test_wrong": 0.06,
        },
        "hsc": {
            "sel_theta": 0.2,
            "cal_R": 0.07,
            "cal_certified_count": 2,
            "test_aucst": hsc_aucst,
            "test_wrong": 0.08,
        },
        "delta_aucst_mean": delta,
        "delta_aucst_ci95": [0.01, 0.03],
        "go_ap": {
            "policy_test_risk_le_rho": True,
            "delta_aucst_mean_ge_0p01": True,
            "delta_aucst_ci_lo_gt_0": True,
        },
    }
    path = root / f"run_{region}_{seed}" / "ap_ltt_fixed_split0.json"
    path.parent.mkdir()
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def test_audit_and_summary_accept_complete_fixed_matrix(tmp_path: Path) -> None:
    regions = ("LV007", "EE001")
    paths = [_write_result(tmp_path, region, seed) for region in regions for seed in range(3)]

    rows = audit_results(paths, regions, (0, 1, 2))
    summary = summarize_rows(rows)

    assert summary["audit"] == {
        "status": "PASS",
        "n_results": 6,
        "n_regions": 2,
        "n_seeds": 3,
        "go_all_count": 6,
        "policy_root_fallback_count": 0,
        "hsc_root_fallback_count": 0,
    }
    ee = summary["across_seed_macro_delta_aucst"]["EE"]
    assert ee["mean"] == pytest.approx(0.021)
    markdown = render_markdown(summary)
    assert "| EE001 |" in markdown
    assert "Risk bound: `iid_hoeffding`" in markdown


def test_audit_rejects_split_hash_mismatch_across_seeds(tmp_path: Path) -> None:
    paths = [
        _write_result(tmp_path, "LV007", seed, cal_hash=("d" * 64 if seed == 2 else None))
        for seed in range(3)
    ]

    with pytest.raises(AuditError, match="do not share one cal/test/split definition"):
        audit_results(paths, ("LV007",), (0, 1, 2))


def test_audit_rejects_missing_result(tmp_path: Path) -> None:
    paths = [_write_result(tmp_path, "LV007", seed) for seed in (0, 1)]

    with pytest.raises(AuditError, match="matrix mismatch"):
        audit_results(paths, ("LV007",), (0, 1, 2))


def test_audit_recomputes_go_flags(tmp_path: Path) -> None:
    path = _write_result(tmp_path, "LV007", 0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["go_ap"]["delta_aucst_mean_ge_0p01"] = False
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AuditError, match="recomputed=True"):
        audit_results([path], ("LV007",), (0,))


def test_audit_accepts_explicit_all_target_population(tmp_path: Path) -> None:
    path = _write_result(tmp_path, "EE001", 0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["population"] = {
        "mode": "all_target",
        "n_target_total": 2100,
        "n_target_eligible": 2100,
        "n_target_excluded": 0,
        "target_only_hcats": ["novel"],
    }
    payload["provenance"]["population_mode"] = "all_target"
    payload["n_test_source_supported"] = 99
    path.write_text(json.dumps(payload), encoding="utf-8")

    rows = audit_results([path], ("EE001",), (0,), population_mode="all_target")

    assert rows[0]["population_mode"] == "all_target"
    assert rows[0]["n_target_excluded"] == 0


def test_audit_accepts_finite_population_risk_bound(tmp_path: Path) -> None:
    path = _write_result(tmp_path, "LV007", 0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["protocol"]["risk_bound"] = "finite_population_serfling_remaining"
    path.write_text(json.dumps(payload), encoding="utf-8")

    rows = audit_results(
        [path],
        ("LV007",),
        (0,),
        risk_bound="finite_population_serfling_remaining",
    )

    assert rows[0]["risk_bound"] == "finite_population_serfling_remaining"


def test_legacy_missing_iid_risk_bound_requires_explicit_opt_in(tmp_path: Path) -> None:
    path = _write_result(tmp_path, "LV007", 0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["protocol"]["risk_bound"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AuditError, match="risk_bound=None"):
        audit_results([path], ("LV007",), (0,))
    rows = audit_results(
        [path],
        ("LV007",),
        (0,),
        allow_legacy_missing_risk_bound=True,
    )

    assert rows[0]["risk_bound"] == "iid_hoeffding"
    assert rows[0]["risk_bound_inferred_from_legacy_evaluator"] is True
