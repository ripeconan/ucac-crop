"""Unit tests for the P0-fixed causal-window + geometry logic in gee_extract_nrw.

Covers the N0-frozen requirement that every consumed acquisition time is <= cutoff
(no future leakage) and that current-season windows never reach into the previous
calendar year. Also checks polygon holes are preserved (not silently filled).
Pure functions only - no GEE/network needed.
"""
from __future__ import annotations
from datetime import date, timedelta

import pytest
from shapely.geometry import Polygon
from shapely import from_wkb

from ptcr.gee_extract_nrw import causal_window, grid_dates, poly_rings
from pyproj import Transformer

_T = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)


def _acq_in_window(start, end, d):
    """An acquisition at day a is in [start,end) iff start <= a < end; causal iff a <= d."""
    return start, end


@pytest.mark.parametrize("trail", [6, 10])
def test_jan1_window_clamped_to_season_start(trail):
    start, end = causal_window(date(2020, 1, 1), 2020, trail)
    assert start == date(2020, 1, 1)           # never reaches Dec of prev year
    assert end == date(2020, 1, 2)             # d+1day, exclusive
    assert end > start


def test_jan7_uses_trailing_only():
    start, end = causal_window(date(2020, 1, 7), 2020, 10)
    assert start == date(2020, 1, 1)           # clamped (Dec 28 < Jan 1)
    assert end == date(2020, 1, 8)


def test_dec27_within_year():
    start, end = causal_window(date(2020, 12, 27), 2020, 10)
    assert start == date(2020, 12, 17)
    assert end == date(2020, 12, 28)


def test_leap_year_feb29():
    start, end = causal_window(date(2020, 2, 29), 2020, 10)
    assert start == date(2020, 2, 19)
    assert end == date(2020, 3, 1)             # still 2020, fine


def test_month_end_jan31():
    start, end = causal_window(date(2021, 1, 31), 2021, 10)
    assert start == date(2021, 1, 21)
    assert end == date(2021, 2, 1)


def test_end_is_exclusive_day_after_cutoff_excluded():
    """An acquisition exactly on d+1day must be excluded (filterDate end exclusive)."""
    d = date(2021, 6, 15)
    start, end = causal_window(d, 2021, 10)
    assert end == d + timedelta(days=1)        # d+1 excluded => last included day is d


@pytest.mark.parametrize("year", [2020, 2021, 2022])
@pytest.mark.parametrize("trail", [6, 10])
def test_no_window_crosses_into_previous_year(year, trail):
    for d in grid_dates(year, 6):
        start, end = causal_window(d, year, trail)
        assert start >= date(year, 1, 1), f"prev-year leak at {d}: start={start}"
        assert start < end


@pytest.mark.parametrize("year", [2020, 2021, 2022])
@pytest.mark.parametrize("trail", [6, 10])
def test_every_consumed_acquisition_le_cutoff(year, trail):
    """For every grid cutoff d, any day a in [start,end) satisfies a <= d."""
    for d in grid_dates(year, 6):
        start, end = causal_window(d, year, trail)
        a = end - timedelta(days=1)            # last included day = end-1 = d
        assert a <= d
        assert start <= a < end


def test_grid_dates_count_and_bounds():
    for year in (2020, 2021, 2022):
        ds = grid_dates(year, 6)
        assert ds[0] == date(year, 1, 1)
        assert ds[-1].year == year             # stays inside the year
        assert 60 <= len(ds) <= 62


def test_polygon_holes_preserved():
    """A polygon with an interior hole yields shell + hole rings (not filled)."""
    shell = [(0, 0), (0, 100), (100, 100), (100, 0), (0, 0)]
    hole = [(40, 40), (40, 60), (60, 60), (60, 40), (40, 40)]
    poly = Polygon(shell, [hole])
    rings = poly_rings(poly, _T)
    assert len(rings) == 2                     # exterior + 1 interior


def test_multipolygon_and_holes_roundtrip():
    from shapely.geometry import MultiPolygon
    shell1 = [(0, 0), (0, 50), (50, 50), (50, 0), (0, 0)]
    hole1 = [(20, 20), (20, 30), (30, 30), (30, 20), (20, 20)]
    shell2 = [(200, 200), (200, 250), (250, 250), (250, 200), (200, 200)]
    mp = MultiPolygon([(shell1, [hole1]), (shell2, [])])
    rings1 = poly_rings(mp.geoms[0], _T)
    rings2 = poly_rings(mp.geoms[1], _T)
    assert len(rings1) == 2 and len(rings2) == 1
