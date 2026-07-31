import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ptcr.pack_archive import pack_archive
from ptcr.packed_data import PackedEuroCropsDataset


def _npz_bytes(value: float) -> bytes:
    buffer = io.BytesIO()
    np.savez(
        buffer,
        data=np.full((2, 13), value, dtype=np.float32),
        dates=np.array(["2021-01-01", "2021-02-01"], dtype="datetime64[D]"),
        center=np.array([24.0, 58.0], dtype=np.float32),
    )
    return buffer.getvalue()


def test_pack_archive_creates_contiguous_arrays(tmp_path: Path) -> None:
    archive = tmp_path / "preprocess.zip"
    filenames = ["LV001_1_3301010401.npz", "EE00A_2_3301010402.npz"]
    with zipfile.ZipFile(archive, "w") as handle:
        for index, filename in enumerate(filenames, start=1):
            handle.writestr(f"preprocess/S2/2021/{filename}", _npz_bytes(index * 1000.0))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": filenames}), encoding="utf-8")
    output = tmp_path / "packed"
    metadata = pack_archive(archive, [split], output, max_length=4, workers=1)

    assert metadata["samples"] == 2
    data = np.load(output / "data.npy", mmap_mode="r")
    dates = np.load(output / "dates.npy", mmap_mode="r")
    assert data.shape == (2, 4, 13)
    # Rows are deterministic because selected filenames are sorted.
    assert np.allclose(data[0, :2], 0.2)
    assert np.allclose(data[1, :2], 0.1)
    assert dates[0].tolist() == [0, 31, -1, -1]
    assert (output / "_SUCCESS").exists()

    dataset = PackedEuroCropsDataset(
        output,
        filenames,
        classes=("3301010401", "3301010402"),
    )
    sample_data, sample_dates, _ = dataset[0]
    assert sample_data.shape == (2, 12)
    assert sample_dates.shape == (2,)

    open_dataset = PackedEuroCropsDataset(
        output,
        filenames,
        classes=("3301010401",),
        allow_unknown=True,
    )
    assert len(open_dataset) == 2
    assert open_dataset[0][2].item() == 0
    assert open_dataset[1][2].item() == -1
