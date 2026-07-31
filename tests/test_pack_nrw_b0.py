from datetime import date

import pandas as pd

from ptcr.pack_nrw_b0 import frozen_roles, month_cutoff_dates


def test_month_cutoffs_are_causal_and_leap_year_aware():
    cutoffs = [date.fromisoformat(value) for value in month_cutoff_dates(2020)]
    assert len(cutoffs) == 12
    assert cutoffs[1] <= date(2020, 2, 29)
    assert cutoffs[2] <= date(2020, 3, 31)
    assert all(left < right for left, right in zip(cutoffs, cutoffs[1:]))


def test_frozen_north_south_split_rows():
    rows = []
    for by in range(2860, 2875):
        rows.append({"ID": by, "by": by})
    frame = pd.DataFrame(rows)
    roles = frozen_roles(frame).tolist()
    assert roles[:3] == ["selection"] * 3
    assert roles[3] == "buffer"
    assert roles[4:11] == ["train"] * 7
    assert roles[11] == "buffer"
    assert roles[12:] == ["evaluation"] * 3
