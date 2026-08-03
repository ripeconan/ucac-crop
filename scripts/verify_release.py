#!/usr/bin/env python3
"""Validate the compact paper-result tables shipped with this release."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "paper"
MANIFEST = RESULTS / "sha256.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    # Result tables are text artefacts. Normalising line endings keeps the
    # content hash stable across Windows and POSIX Git checkouts.
    digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], *names: str) -> float:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return float(value)
    raise KeyError(f"none of {names!r} found in row")


def close(actual: float, expected: float, tolerance: float = 5e-7) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"expected {expected:.9f}, found {actual:.9f}")


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = RESULTS / name
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {name}: {actual}")

    primary = rows("figure4_primary_evidence.csv")
    nrw = next(row for row in primary if row.get("label", "").startswith("NRW frozen"))
    quinton = next(
        row for row in primary if row.get("label", "").startswith("Quinton 2019 disjoint")
    )
    close(as_float(nrw, "estimate", "delta_aucst", "Delta AUCST"), 0.019011)
    close(as_float(quinton, "estimate", "delta_aucst", "Delta AUCST"), 0.009863)

    common = rows("figure4_common_core.csv")
    nrw_ucac = next(
        row
        for row in common
        if row.get("dataset") == "NRW" and row.get("method") == "Ordered UCAC"
    )
    close(as_float(nrw_ucac, "aucst_delta", "Delta AUCST"), 0.023710)

    frontier = rows("table_s8_full_threshold_frontier.csv")
    if len(frontier) < 50:
        raise AssertionError("threshold frontier is unexpectedly incomplete")

    gap = rows("figure_s9_gap_rows.csv")
    if len(gap) != 9:
        raise AssertionError(f"expected 9 dataset-seed gap rows, found {len(gap)}")

    foregrounded = rows("foregrounded_audit_stats.csv")
    by_id = {row["record_id"]: row for row in foregrounded}
    required = {
        "catcrops_2023_all_aucst_mean": 0.004170026919033972,
        "catcrops_2023_all_wrong_mean": 0.013960436300505447,
        "catcrops_n0_seed6_oof_auc": 0.9841623153864221,
        "catcrops_n0_seed6_prevalence": 0.004326851629571201,
        "nrw_external_v2_full_ordered_aucst": 0.019952265728629386,
        "nrw_external_v2_full_ordered_wrong": -0.0018333333333333333,
    }
    for record_id, expected in required.items():
        if record_id not in by_id:
            raise AssertionError(f"missing foregrounded audit row: {record_id}")
        close(float(by_id[record_id]["estimate"]), expected)
    if "previous-differs (rotation) stratum" not in {
        row["population"] for row in rows("figure1_catcrops_history_effects.csv")
    }:
        raise AssertionError("Figure 1 conditional estimand is not explicitly labelled")

    print(f"verified {len(manifest['files'])} files and headline result contracts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
