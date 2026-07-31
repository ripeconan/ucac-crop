from ptcr.audit_catcrops import _hdf5_key


def test_hdf5_key_matches_absolute_paths_stored_in_index() -> None:
    assert _hdf5_key("/media/data/parcel.csv") == "media/data/parcel.csv"
    assert _hdf5_key("media/data/parcel.csv") == "media/data/parcel.csv"
