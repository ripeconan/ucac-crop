import json
from pathlib import Path

from ptcr.summarize_nrw_geometry_qualified_hazard import summarize


def _result(path: Path, kind: str, blocks: dict, source: str) -> None:
    path.write_text(json.dumps({"configurations": {kind: {"matched_risk_target": {
        "0.06": {"source": source, "target_paired_block_differences": blocks}
    }}}}))


def test_zero_fallback_combines_core_effect_over_full_population(tmp_path: Path) -> None:
    full_blocks = {str(i): {"n": 100, "aucst": 9.0, "mean_wrong": 9.0}
                   for i in range(10)}
    core_blocks = {str(i): {"n": 80, "aucst": .01, "mean_wrong": -.001}
                   for i in range(10)}
    full, core, meta = tmp_path / "full.json", tmp_path / "core.json", tmp_path / "meta.json"
    _result(full, "full", full_blocks, "ignored_full_method")
    _result(core, "core", core_blocks, "source_refit_epistemic")
    meta.write_text("{}")
    result = summarize(full, core, meta)
    assert abs(result["core_coverage"] - .8) < 1e-12
    assert abs(result["aucst_delta"] - .008) < 1e-12
    assert abs(result["wrong_delta"] + .0008) < 1e-12
    assert result["pass"] is True
