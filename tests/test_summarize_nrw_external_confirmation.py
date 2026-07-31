import json
from pathlib import Path
from types import SimpleNamespace

from ptcr.summarize_nrw_external_confirmation import run


def _result(path: Path, kind: str, gain: float, wrong: float) -> None:
    row = {
        "source": "epistemic_dual", "target_aucst_delta": gain,
        "target_wrong_delta": wrong, "target_veto_rate": .1,
        "target_aucst_block_bootstrap": {"ci95_low": .001, "ci95_high": .02, "n_blocks": 75},
        "target_baseline": {"aucst": .4, "mean_wrong": .04},
        "target_method": {"aucst": .4 + gain, "mean_wrong": .04 + wrong},
    }
    path.write_text(json.dumps({
        "scope": "EXTERNAL_POST_TEMPORAL_DEVELOPMENT",
        "configurations": {kind: {"matched_risk_target": {"0.02": row, "0.06": row}}},
    }))


def test_external_verdict_requires_all_four_pipelines(tmp_path: Path) -> None:
    files = {}
    for scope in ("all", "known"):
        for kind in ("full", "core"):
            path = tmp_path / f"{scope}_{kind}.json"
            _result(path, kind, .01, .001)
            files[f"{kind}_{scope}"] = str(path)
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"role": "UNTOUCHED"}))
    output = tmp_path / "summary.json"
    payload = run(SimpleNamespace(**files, meta=str(meta), output=str(output)))
    assert payload["verdict"] == "EXTERNAL_GEOGRAPHIC_CONFIRMATION_PASS"
    failed = Path(files["core_known"])
    _result(failed, "core", .004, .001)
    payload = run(SimpleNamespace(**files, meta=str(meta), output=str(output)))
    assert payload["verdict"] == "EXTERNAL_GEOGRAPHIC_CONFIRMATION_FAIL"
