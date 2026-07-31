from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptcr.pack_sandboxnl_flevoland import FLOAT_S1_FIELDS, aggregate_orbit_months, feature_names
from ptcr.pack_sandboxnl_national import (
    NATIONAL_RELATIVE_ORBITS,
    block_roles,
    density_neutral_indices,
    outside_province_mask,
)


def test_density_neutral_sampler_round_robins_blocks() -> None:
    ids = np.arange(12)
    blocks = np.asarray(["dense"] * 9 + ["a", "b", "c"])
    selected = density_neutral_indices(ids, blocks, 4)
    assert set(blocks[selected].tolist()) == {"dense", "a", "b", "c"}
    assert np.array_equal(selected, density_neutral_indices(ids, blocks, 4))


def test_block_roles_are_deterministic_and_group_safe() -> None:
    blocks = np.asarray([f"b{index}" for index in range(200) for _ in range(2)])
    first = block_roles(blocks)
    second = block_roles(blocks)
    assert np.array_equal(first, second)
    assert {"train", "selection", "evaluation"}.issubset(set(first.tolist()))
    for block in np.unique(blocks):
        assert len(set(first[blocks == block].tolist())) == 1


def test_national_layout_includes_region_specific_orbit() -> None:
    width = len(FLOAT_S1_FIELDS) + 2
    assert NATIONAL_RELATIVE_ORBITS == (15, 37, 88, 110, 139, 161)
    assert len(feature_names(NATIONAL_RELATIVE_ORBITS)) == len(NATIONAL_RELATIVE_ORBITS) * width
    timestamp = pd.Timestamp("2018-01-10")
    origin = pd.Timestamp("1900-01-01")
    hours = np.asarray([(timestamp - origin) / pd.Timedelta(hours=1)])
    values = np.ones((1, len(FLOAT_S1_FIELDS)), dtype=np.float32)
    packed, counts = aggregate_orbit_months(
        hours,
        np.asarray([139]),
        values,
        year=2018,
        relative_orbits=NATIONAL_RELATIVE_ORBITS,
    )
    orbit_index = NATIONAL_RELATIVE_ORBITS.index(139)
    assert counts[0, orbit_index] == 1
    assert packed[0, orbit_index * width + len(FLOAT_S1_FIELDS) + 1] == 1.0


def test_province_exclusion_uses_every_audited_year() -> None:
    frame = pd.DataFrame(
        {
            "cf2017": [10, 20, 30],
            "cf2018": [11, 21, 31],
            "cf2019": [12, 22, 32],
        }
    )
    paths = {
        year: [Path("Prov_Drenthe.nc"), Path("Prov_Flevoland.nc")]
        for year in (2017, 2018, 2019)
    }
    locators = {
        2017: {10: (0, 0, 0.0, 0.0), 20: (0, 1, 0.0, 0.0), 30: (0, 2, 0.0, 0.0)},
        2018: {11: (1, 0, 0.0, 0.0), 21: (0, 1, 0.0, 0.0), 31: (0, 2, 0.0, 0.0)},
        2019: {12: (0, 0, 0.0, 0.0), 22: (0, 1, 0.0, 0.0), 32: (1, 2, 0.0, 0.0)},
    }
    mask = outside_province_mask(frame, paths, locators, "Flevoland")
    assert mask.tolist() == [False, True, False]
