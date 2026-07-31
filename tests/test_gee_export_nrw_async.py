from datetime import date

from pathlib import Path

import pandas as pd

from ptcr.gee_export_nrw_async import (
    NRW_S1_RELATIVE_ORBITS,
    cutoff_prefix,
    prefixed_band_names,
    select_manifest_drive_file,
    wide_csv_to_long,
)


def test_nrw_relative_orbit_channels_are_frozen_and_disjoint():
    assert NRW_S1_RELATIVE_ORBITS == {
        "ASCENDING": (15, 117),
        "DESCENDING": (66, 139),
    }
    assert set(NRW_S1_RELATIVE_ORBITS["ASCENDING"]).isdisjoint(
        NRW_S1_RELATIVE_ORBITS["DESCENDING"])


def test_cutoff_prefix_is_stable_iso_compact():
    assert cutoff_prefix(date(2020, 2, 29)) == "c20200229"


def test_s2_export_band_names_are_unique_and_complete():
    names = prefixed_band_names(date(2022, 7, 6), "S2")
    assert len(names) == 14
    assert len(set(names)) == len(names)
    assert names[0] == "c20220706_B2"
    assert names[-1] == "c20220706_nimg"


def test_s1_export_band_names_are_unique_and_complete():
    names = prefixed_band_names(date(2022, 7, 6), "S1")
    assert len(names) == 8
    assert names == [
        "c20220706_VV", "c20220706_VH", "c20220706_vpix",
        "c20220706_vmask", "c20220706_avail", "c20220706_norb",
        "c20220706_s1inc", "c20220706_nimg",
    ]


def test_wide_s1_csv_converts_to_causal_long_rows(tmp_path: Path):
    cutoffs = [date(2022, 1, 1), date(2022, 1, 7)]
    row = {"pid": 7, "kind": "full", "geom_sha": "a" * 64, "area_m2": 800.0}
    for cutoff in cutoffs:
        values = dict(zip(prefixed_band_names(cutoff, "S1"),
                          [-12.0, -19.0, 2.0, 1.0, 1640995200000, 1.0, 35.0, 2.0]))
        row.update(values)
    csv_path = tmp_path / "wide.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    task = {"sensor": "S1", "orbit": "ASCENDING", "relative_orbit": 15, "year": 2022,
            "cutoffs": [x.isoformat() for x in cutoffs]}
    long = wide_csv_to_long(csv_path, task, scale=20)
    assert len(long) == 2
    assert long.cutoff.tolist() == ["2022-01-01", "2022-01-07"]
    assert long.window_start.tolist() == ["2022-01-01", "2022-01-01"]
    assert long.region_n_acq.tolist() == [2, 2]
    assert long.n_orbits.tolist() == [1.0, 1.0]
    assert long.relative_orbit.tolist() == [15, 15]
    assert long.estimated_valid_pixel_count.tolist() == [2, 2]


def test_duplicate_drive_output_binds_to_resumed_manifest_task():
    task = {"description": "x", "file_name_prefix": "x",
            "submitted_utc": "2026-07-29T13:41:32Z"}
    old = {"id": "old", "createdTime": "2026-07-29T13:18:23Z", "name": "x.csv"}
    formal = {"id": "formal", "createdTime": "2026-07-29T13:41:49Z", "name": "x.csv"}
    selected, candidates = select_manifest_drive_file(task, [old, formal])
    assert selected["id"] == "formal"
    assert len(candidates) == 2
