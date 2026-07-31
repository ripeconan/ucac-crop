from __future__ import annotations

import numpy as np
import pandas as pd

from ptcr.pack_sandboxnl_flevoland import (
    FLOAT_S1_FIELDS,
    RELATIVE_ORBITS,
    aggregate_orbit_months,
    feature_names,
    one_to_one_mask,
    smoke_roles,
    spatial_blocks,
    valid_acquisition_mask,
)


def test_one_to_one_mask_requires_unique_complete_annual_ids() -> None:
    frame = pd.DataFrame(
        {
            "cf2017": [1, 2, 2, 4],
            "cf2018": [11, 12, 13, 14],
            "cf2019": [21, 22, 23, np.nan],
            "c2017": ["a", "b", "c", "d"],
            "c2018": ["a", "b", "c", "d"],
            "c2019": ["a", "b", "c", ""],
        }
    )
    assert one_to_one_mask(frame).tolist() == [True, False, False, False]


def test_valid_acquisition_mask_rejects_fill_and_wrong_object() -> None:
    times = np.asarray([1_030_000.0, 9.96921e36, 1_030_010.0])
    object_ids = np.asarray([7, 7, 8])
    assert valid_acquisition_mask(times, object_ids, 7).tolist() == [True, False, False]


def test_orbit_month_aggregation_is_causal_and_separate() -> None:
    origin = pd.Timestamp("1900-01-01")
    dates = pd.to_datetime(["2018-01-05", "2018-01-20", "2018-02-02"])
    hours = ((dates - origin) / pd.Timedelta(hours=1)).to_numpy(dtype=np.float64)
    orbits = np.asarray([15, 15, 37])
    values = np.stack(
        [np.arange(1, len(FLOAT_S1_FIELDS) + 1, dtype=np.float32) * scale for scale in (1, 3, 5)]
    )
    packed, counts = aggregate_orbit_months(hours, orbits, values, year=2018)
    width = len(FLOAT_S1_FIELDS) + 2
    np.testing.assert_allclose(
        packed[0, : len(FLOAT_S1_FIELDS)], values[:2].mean(axis=0)
    )
    assert packed[0, len(FLOAT_S1_FIELDS)] == 2
    assert packed[0, len(FLOAT_S1_FIELDS) + 1] == 1
    np.testing.assert_allclose(
        packed[1, width : width + len(FLOAT_S1_FIELDS)], values[2]
    )
    assert counts[0, 0] == 2
    assert counts[1, 1] == 1
    assert len(feature_names()) == len(RELATIVE_ORBITS) * width


def test_orbit_month_aggregation_rejects_cross_year_acquisition() -> None:
    origin = pd.Timestamp("1900-01-01")
    hours = np.asarray([(pd.Timestamp("2019-01-01") - origin) / pd.Timedelta(hours=1)])
    values = np.ones((1, len(FLOAT_S1_FIELDS)), dtype=np.float32)
    with np.testing.assert_raises(AssertionError):
        aggregate_orbit_months(hours, np.asarray([15]), values, year=2018)


def test_spatial_smoke_roles_are_block_consistent() -> None:
    lat = np.linspace(52.2, 53.0, 400)
    lon = np.linspace(5.2, 5.8, 400)
    blocks = spatial_blocks(lon, lat, 5.0)
    roles = smoke_roles(lat, 5.0)
    assert {"train", "selection", "evaluation", "buffer"}.issubset(set(roles))
    for block in np.unique(blocks):
        assert len(set(roles[blocks == block])) == 1
