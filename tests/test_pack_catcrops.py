import numpy as np

from ptcr.pack_catcrops import _relative_days


def test_relative_days_preserves_previous_and_current_year() -> None:
    values = np.array(["2022-01-01", "2022-12-31", "2023-01-01"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(_relative_days(values, 2023), [-365, -1, 0])
