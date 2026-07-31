import pytest

from ptcr.hcat import hcat_path, parse_parcel_filename


def test_hcat_path_removes_trailing_zero_levels() -> None:
    assert hcat_path("3301010400") == (
        "3300000000",
        "3301000000",
        "3301010000",
        "3301010400",
    )


def test_hcat_path_keeps_fine_leaf() -> None:
    assert hcat_path("3301010401")[-2:] == ("3301010400", "3301010401")


def test_parse_filename() -> None:
    item = parse_parcel_filename("S2/2021/LV005_12418831_3301030000.npz")
    assert item.country == "LV"
    assert item.nuts3 == "LV005"
    assert item.parcel == "12418831"
    assert item.hcat == "3301030000"


def test_parse_alphanumeric_nuts3() -> None:
    item = parse_parcel_filename("EE00A_20220894_3302000000.npz")
    assert item.country == "EE"
    assert item.nuts3 == "EE00A"


def test_rejects_malformed_code() -> None:
    with pytest.raises(ValueError):
        hcat_path("3301")
