import json
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np

from ptcr.train_zuericrop_backbone import run


def _tiny_pack(tmp_path: Path) -> Path:
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    pack = pack_dir / "tiny.h5"
    rng = np.random.default_rng(4)
    data = rng.integers(0, 10000, size=(10, 4, 4, 4, 3), dtype=np.int16)
    gt = np.ones((10, 4, 4, 1), dtype=np.int16)
    gt[1::2] = 2
    instance = np.empty((10, 4, 4, 1), dtype=np.int32)
    for index in range(10):
        instance[index] = 100 + index
    with h5py.File(pack, "w") as handle:
        handle.attrs["schema_version"] = 1
        handle.attrs["protocol"] = "synthetic"
        handle.attrs["split_sha256"] = "synthetic"
        handle.create_dataset("data", data=data)
        handle.create_dataset("gt", data=gt)
        handle.create_dataset("gt_instance", data=instance)
        handle.create_dataset("sample_index", data=np.arange(10))
        handle.create_dataset("fold", data=np.repeat(np.arange(5), 2))
        handle.create_dataset("component_id", data=np.arange(10))
        hierarchy = handle.create_group("hierarchy")
        hierarchy.create_dataset("raw_gt", data=np.array([1, 2]))
        hierarchy.create_dataset("coarse_index", data=np.array([0, 0]))
        hierarchy.create_dataset("middle_index", data=np.array([0, 1]))
        hierarchy.create_dataset("fine_index", data=np.array([0, 1]))
        hierarchy.create_dataset("fine_to_middle", data=np.array([0, 1]))
        hierarchy.create_dataset("fine_to_coarse", data=np.array([0, 0]))
        hierarchy.create_dataset("middle_to_coarse", data=np.array([0, 0]))
        strings = h5py.string_dtype("utf-8")
        hierarchy.create_dataset("coarse_names", data=np.array(["crop"], dtype=strings))
        hierarchy.create_dataset("middle_names", data=np.array(["a", "b"], dtype=strings))
        hierarchy.create_dataset("fine_names", data=np.array(["a", "b"], dtype=strings))
        support = handle.create_group("support")
        support.create_dataset("coarse_pixels_by_fold", data=np.full((5, 1), 32))
        support.create_dataset("middle_pixels_by_fold", data=np.full((5, 2), 16))
        support.create_dataset("fine_pixels_by_fold", data=np.full((5, 2), 16))
    metadata = {
        "protocol": "synthetic",
        "population": "synthetic",
        "pack_sha256": "synthetic",
        "split_sha256": "synthetic",
        "labels_sha256": "synthetic",
        "source_sha256": "synthetic",
    }
    (pack_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return pack


def test_one_epoch_smoke_writes_complete_provenance(tmp_path: Path) -> None:
    output = tmp_path / "result"
    result = run(
        Namespace(
            pack=str(_tiny_pack(tmp_path)),
            architecture="temporal_pool_2d",
            fold=0,
            seed=42,
            channels="0,1,2",
            time_stride=2,
            hidden_dim=8,
            batch_size=2,
            workers=0,
            epochs=1,
            patience=1,
            min_delta=0.0,
            lr=1e-3,
            weight_decay=1e-4,
            grad_clip=5.0,
            amp=False,
            device="cpu",
            output=str(output),
            allow_nonfrozen_pack=True,
        )
    )
    assert result["status"] == "complete"
    assert result["best_epoch"] == 1
    assert (output / "config.json").exists()
    assert (output / "epoch_log.jsonl").exists()
    assert (output / "best.pt").exists()
    assert (output / "confusions.npz").exists()
    assert (output / "_SUCCESS").exists()


def test_resume_continues_from_parent_epoch_and_records_parent(tmp_path: Path) -> None:
    pack = _tiny_pack(tmp_path)

    def arguments(output: Path, epochs: int, resume_checkpoint: str = "") -> Namespace:
        return Namespace(
            pack=str(pack),
            architecture="temporal_pool_2d",
            fold=0,
            seed=42,
            channels="0,1,2",
            time_stride=2,
            hidden_dim=8,
            batch_size=2,
            workers=0,
            epochs=epochs,
            patience=1,
            min_delta=0.0,
            lr=1e-3,
            weight_decay=1e-4,
            grad_clip=5.0,
            amp=False,
            device="cpu",
            output=str(output),
            resume_checkpoint=resume_checkpoint,
            allow_nonfrozen_pack=True,
        )

    parent = tmp_path / "parent"
    run(arguments(parent, 1))
    continued = tmp_path / "continued"
    result = run(arguments(continued, 2, str(parent / "best.pt")))

    assert result["history"][0]["epoch"] == 2
    config = json.loads((continued / "config.json").read_text(encoding="utf-8"))
    assert config["resume"]["parent_epoch"] == 1
    assert config["resume"]["checkpoint"] == str((parent / "best.pt").resolve())
