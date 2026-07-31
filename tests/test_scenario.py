import json
from pathlib import Path

from ptcr.audit_scenario import audit_scenario
from ptcr.packed_data import build_scenario


def _write(path: Path, payload: dict[str, list[str]]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_audit_scenario_finds_deepest_source_supported_ancestor(tmp_path: Path) -> None:
    source = _write(
        tmp_path / "source.json",
        {"train": ["LV001_1_3301010401.npz", "LV001_2_3301030000.npz"]},
    )
    target = _write(
        tmp_path / "target.json",
        {
            "test": [
                "EE00A_3_3301010402.npz",
                "EE00A_4_3301030000.npz",
            ]
        },
    )
    result = audit_scenario(source, target)
    assert result["shared_classes"] == 1
    assert result["target_only_classes"] == ["3301010402"]
    assert result["target_partitions"]["test"]["source_unseen_samples"] == 1
    assert result["target_partitions"]["test"]["deepest_supported_ancestor_depth"] == {"4": 1}


def test_open_source_scenario_keeps_target_only_leaves(tmp_path: Path) -> None:
    source = _write(
        tmp_path / "source.json",
        {
            "train": ["LV001_1_3301010401.npz"],
            "val": ["LV001_2_3301030000.npz"],
        },
    )
    target = _write(
        tmp_path / "target.json",
        {
            "test": [
                "EE00A_3_3301010401.npz",
                "EE00A_4_3301010402.npz",
            ]
        },
    )
    scenario = build_scenario("open_source", source, target)
    assert scenario.open_target
    assert scenario.classes == ("3301010401", "3301030000")
    assert len(scenario.test_files) == 2
