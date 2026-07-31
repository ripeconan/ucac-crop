import importlib.util
import io
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).parents[1] / "scripts" / "export_quinton_prefix_logits.py"
_SPEC = importlib.util.spec_from_file_location("export_quinton_prefix_logits", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

acquisition_dates = _MODULE.acquisition_dates
deterministic_subset = _MODULE.deterministic_subset
month_prefix_lengths = _MODULE.month_prefix_lengths
official_fold_by_field = _MODULE.official_fold_by_field
sample_pixels = _MODULE.sample_pixels
physical_block_subset = _MODULE.physical_block_subset
bulk_read_members = _MODULE.bulk_read_members
inference_batches = _MODULE.inference_batches


def test_official_folds_are_complete_and_deterministic():
    ids = [f"{i:04d}" for i in range(103)]
    first = official_fold_by_field(ids)
    second = official_fold_by_field(list(reversed(ids)))
    assert first == second
    counts = np.bincount(list(first.values()), minlength=5)
    assert counts.max() - counts.min() <= 1


def test_hash_subset_is_order_independent():
    ids = [str(i) for i in range(30)]
    assert deterministic_subset(ids, 7, "test") == deterministic_subset(ids[::-1], 7, "test")


def test_physical_block_subset_is_deterministic_unique_and_covers_frame():
    ids = [str(i) for i in range(1000)]
    selected = physical_block_subset(ids, 200, "test", n_blocks=20)
    assert selected == physical_block_subset(ids, 200, "test", n_blocks=20)
    assert len(selected) == len(set(selected)) == 200
    covered_deciles = {int(value) // 100 for value in selected}
    assert covered_deciles == set(range(10))


def test_inference_batches_never_expose_upstream_batch_size_two_bug():
    batches = inference_batches(list(range(258)), 128)
    assert [len(batch) for batch in batches] == [128, 128, 1, 1]
    assert [item for batch in batches for item in batch] == list(range(258))
    assert inference_batches([4, 5], 128) == [[4], [5]]


def test_prefix_lengths_use_calendar_month_ends():
    raw = {"2020": {"0": "0101", "1": "0229", "2": "0301", "3": "1231"}}
    dates, positions = acquisition_dates("2020", raw)
    lengths = month_prefix_lengths(dates, 2020)
    assert dates.tolist() == [
        date(2020, 1, 1),
        date(2020, 2, 29),
        date(2020, 3, 1),
        date(2020, 12, 31),
    ]
    assert positions[0] < 0 < positions[-1]
    assert lengths.tolist() == [1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4]


def test_pixel_sampling_and_padding_are_deterministic():
    x = np.arange(2 * 3 * 70).reshape(2, 3, 70)
    a, am = sample_pixels(x, "parcel")
    b, bm = sample_pixels(x, "parcel")
    assert a.shape == (2, 3, 64)
    assert np.array_equal(a, b)
    assert np.array_equal(am, bm)
    small, mask = sample_pixels(x[:, :, :3], "small")
    assert small.shape == (2, 3, 64)
    assert mask.sum() == 3
    assert np.array_equal(small[:, :, 3], small[:, :, 0])


def test_bulk_zip_read_matches_members(tmp_path):
    archive_path = tmp_path / "arrays.zip"
    expected = []
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index in range(5):
            handle = io.BytesIO()
            np.save(handle, np.arange(index + 3), allow_pickle=False)
            raw = handle.getvalue()
            expected.append(raw)
            archive.writestr(f"data/{index}.npy", raw)
    with zipfile.ZipFile(archive_path) as archive:
        infos = [archive.getinfo(f"data/{index}.npy") for index in range(5)]
        assert bulk_read_members(archive, infos) == expected
