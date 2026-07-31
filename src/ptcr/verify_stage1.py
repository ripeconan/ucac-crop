"""Fail-closed completeness, hash, and numeric audit for Stage 1 assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_finite(value: Any, location: str = "root") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite value at {location}: {value}")
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_finite(child, f"{location}[{index}]")


def _verify_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _assert_finite(payload, str(path))
    return payload


def _verify_records(root: Path, records: dict[str, Any]) -> int:
    checked = 0
    for name, expected in records.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(expected["bytes"]):
            raise ValueError(f"byte-size mismatch: {path}")
        if _sha256(path) != expected["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        checked += 1
    return checked


def _verify_artifact_output(output: Path) -> int:
    success = output / "artifacts" / "_SUCCESS"
    manifest_path = output / "artifacts" / "manifest.json"
    metrics_path = output / "metrics.json"
    for path in (success, manifest_path, metrics_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = _verify_json(manifest_path)
    _verify_json(metrics_path)
    if manifest.get("status") != "PASS":
        raise ValueError(f"artifact manifest did not pass: {manifest_path}")
    if manifest.get("metrics_sha256") != _sha256(metrics_path):
        raise ValueError(f"metrics hash mismatch: {metrics_path}")
    return _verify_records(output / "artifacts", manifest["artifacts"])


def _verify_cat_logits(output: Path) -> int:
    for filename in ("_SUCCESS", "metadata.json", "completion.json"):
        if not (output / filename).is_file():
            raise FileNotFoundError(output / filename)
    metadata = _verify_json(output / "metadata.json")
    completion = _verify_json(output / "completion.json")
    if completion.get("status") != "PASS" or metadata.get("aggregate_reproduction") != "PASS":
        raise ValueError(f"Cat logits did not pass reproduction checks: {output}")
    return _verify_records(output, completion["artifacts"])


def verify(stage_root: Path) -> dict[str, Any]:
    models = ("transformer", "tempcnn", "gru")
    histories = ("current_year", "two_year")
    seeds = (42, 0, 7)
    counts = {
        "cat_logits": 0,
        "cat_flat_hsc": 0,
        "cat_hindsight_oracle": 0,
        "cat_ects_views": 0,
        "cat_firmbound_cfl": 0,
        "euro_closed_hsc": 0,
        "euro_closed_ects": 0,
        "euro_closed_firmbound_cfl": 0,
        "euro_open_hsc": 0,
        "euro_open_prohoc": 0,
        "euro_open_hindsight_oracle": 0,
        "firmbound_gp_diagnostics": 0,
        "hashed_artifacts": 0,
    }
    for model in models:
        for history in histories:
            for seed in seeds:
                name = f"{model}_{history}_seed{seed}"
                counts["hashed_artifacts"] += _verify_cat_logits(
                    stage_root / "catcrops_logits" / name
                )
                counts["cat_logits"] += 1
                for key, path in (
                    ("cat_flat_hsc", stage_root / "catcrops_flat_hsc" / name),
                    (
                        "cat_hindsight_oracle",
                        stage_root / "catcrops_hindsight_oracle" / name,
                    ),
                    (
                        "cat_firmbound_cfl",
                        stage_root / "firmbound" / "catcrops" / name / "cfl",
                    ),
                ):
                    counts["hashed_artifacts"] += _verify_artifact_output(path)
                    counts[key] += 1
                for view in ("all", "exclude_same_id"):
                    counts["hashed_artifacts"] += _verify_artifact_output(
                        stage_root / "catcrops_ects" / name / view
                    )
                    counts["cat_ects_views"] += 1

    for seed in seeds:
        closed = stage_root / "euro_closed79" / f"transformer_seed{seed}"
        for key, path in (
            ("euro_closed_hsc", closed / "hsc"),
            ("euro_closed_ects", closed / "ects"),
            (
                "euro_closed_firmbound_cfl",
                stage_root
                / "firmbound"
                / "euro_closed79"
                / f"transformer_seed{seed}"
                / "cfl",
            ),
        ):
            counts["hashed_artifacts"] += _verify_artifact_output(path)
            counts[key] += 1
        opened = stage_root / "euro_open_source" / f"transformer_seed{seed}"
        for key, path in (
            ("euro_open_hsc", opened / "hsc"),
            ("euro_open_prohoc", opened / "prohoc"),
            ("euro_open_hindsight_oracle", opened / "hindsight_oracle"),
        ):
            counts["hashed_artifacts"] += _verify_artifact_output(path)
            counts[key] += 1

    for path in (
        stage_root
        / "firmbound"
        / "euro_closed79"
        / "transformer_seed42"
        / "gp_diagnostic",
        stage_root
        / "firmbound"
        / "catcrops"
        / "transformer_current_year_seed42"
        / "gp_diagnostic",
        stage_root
        / "firmbound"
        / "catcrops"
        / "transformer_two_year_seed42"
        / "gp_diagnostic",
    ):
        counts["hashed_artifacts"] += _verify_artifact_output(path)
        counts["firmbound_gp_diagnostics"] += 1

    for filename in (
        "cat_hsc_bootstrap.json",
        "prohoc_vs_hsc_bootstrap.json",
        "early_stopping_bootstrap.json",
    ):
        _verify_json(stage_root / "statistics" / filename)
    expected = {
        "cat_logits": 18,
        "cat_flat_hsc": 18,
        "cat_hindsight_oracle": 18,
        "cat_ects_views": 36,
        "cat_firmbound_cfl": 18,
        "euro_closed_hsc": 3,
        "euro_closed_ects": 3,
        "euro_closed_firmbound_cfl": 3,
        "euro_open_hsc": 3,
        "euro_open_prohoc": 3,
        "euro_open_hindsight_oracle": 3,
        "firmbound_gp_diagnostics": 3,
    }
    for key, value in expected.items():
        if counts[key] != value:
            raise ValueError(f"unexpected {key} count: {counts[key]} != {value}")
    return {"status": "PASS", "expected": expected, "observed": counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.stage_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    marker = args.stage_root / "_SUCCESS"
    marker.write_text(_sha256(args.output) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
