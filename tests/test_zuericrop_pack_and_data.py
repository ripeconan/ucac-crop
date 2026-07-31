from pathlib import Path

import h5py
import numpy as np
import torch

from ptcr.pack_zuericrop_retained import (
    InstanceLabelAudit,
    build_retained_pack,
    hierarchy_mapping,
    validate_split,
)
from ptcr.zuericrop_data import ZueriCropPackDataset, audit_role_isolation, fold_roles


def _labels(path: Path) -> None:
    path.write_text(
        "GT,LNF_code,1st_tier,2nd_tier,3rd_tier,4th_tier_ENG\n"
        "1,A,Vegetation,Field crops,Cereal,Wheat\n"
        "2,B,Vegetation,Field crops,Legume,Pea\n"
        "3,C,Undefined,Other,Other,Ignored\n",
        encoding="utf-8",
    )


def _source_and_split(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "source.h5"
    data = np.arange(10 * 4 * 4 * 4 * 9, dtype=np.int16).reshape(10, 4, 4, 4, 9)
    gt = np.ones((10, 4, 4, 1), dtype=np.int16)
    gt[1::2] = 2
    gt[0, 0, 0, 0] = 3
    instance = np.zeros((10, 4, 4, 1), dtype=np.int32)
    for index in range(10):
        instance[index, ..., 0] = 100 + index
    with h5py.File(source, "w") as handle:
        handle.create_dataset("data", data=data)
        handle.create_dataset("gt", data=gt)
        handle.create_dataset("gt_instance", data=instance)
    labels = tmp_path / "labels.csv"
    _labels(labels)
    split = tmp_path / "split.npz"
    np.savez_compressed(
        split,
        sample_index=np.arange(10, dtype=np.int32),
        fold=np.repeat(np.arange(5, dtype=np.int8), 2),
        component_id=np.arange(10, dtype=np.int32),
    )
    return source, labels, split


def test_hierarchy_mapping_is_compact_and_tree_consistent(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    _labels(labels)
    result = hierarchy_mapping(labels)
    assert result["raw_gt"].tolist() == [1, 2]
    assert result["coarse_names"] == ["Field crops"]
    assert result["middle_names"] == ["Cereal", "Legume"]
    assert result["fine_names"] == ["Pea", "Wheat"]
    assert result["fine_to_coarse"].tolist() == [0, 0]


def test_pack_and_loader_preserve_frozen_axes_and_role_isolation(tmp_path: Path) -> None:
    source, labels, split = _source_and_split(tmp_path)
    output = tmp_path / "pack"
    metadata = build_retained_pack(
        source,
        labels,
        split,
        output,
        batch_size=3,
        require_frozen_protocol=False,
        protocol_name="synthetic_component_safe",
    )
    pack = Path(metadata["pack"])
    assert metadata["split_audit"]["cross_fold_components"] == 0
    assert (output / "_SUCCESS").exists()
    with h5py.File(pack, "r") as handle:
        assert handle["data"].shape == (10, 4, 4, 4, 9)
        assert handle["sample_index"][:].tolist() == list(range(10))
        assert handle["support/fine_pixels_by_fold"].shape == (5, 2)

    roles = fold_roles(np.repeat(np.arange(5), 2), 0)
    assert roles["test"].tolist() == [0, 1]
    assert roles["validation"].tolist() == [2, 3]
    assert roles["train"].tolist() == [4, 5, 6, 7, 8, 9]
    dataset = ZueriCropPackDataset(
        pack,
        "train",
        test_fold=0,
        channels=(0, 2, 4),
        time_stride=2,
        require_frozen_protocol=False,
    )
    item = dataset[0]
    assert item["image"].shape == (2, 3, 4, 4)
    assert item["image"].dtype == torch.float32
    assert set(item) == {
        "image", "coarse", "middle", "fine", "instance", "sample_index", "component_id", "fold"
    }
    assert item["sample_index"].item() == 4
    assert (item["fine"] >= 0).all()
    dataset.close()


def test_split_and_role_audits_reject_component_leakage() -> None:
    arrays = {
        "sample_index": np.arange(5),
        "fold": np.arange(5),
        "component_id": np.array([9, 9, 10, 11, 12]),
    }
    try:
        validate_split(arrays, require_frozen_protocol=False)
    except ValueError as error:
        assert "crossing folds" in str(error)
    else:
        raise AssertionError("cross-fold component should fail")
    try:
        audit_role_isolation(arrays["fold"], arrays["component_id"], 0)
    except ValueError as error:
        assert "leakage" in str(error)
    else:
        raise AssertionError("role leakage should fail")


def test_instance_label_audit_reports_boundary_mixture_but_only_fails_cross_fold() -> None:
    audit = InstanceLabelAudit()
    audit.update(
        np.array([[0, 0], [1, -1]]),
        np.array([[12, 12], [12, 0]]),
        fold=0,
    )
    result = audit.result()
    assert result["status"] == "PASS"
    assert result["mixed_fine_label_instance_ids"] == 1
    assert result["nonmajority_fine_pixels"] == 1
    assert result["global_majority_tie_instance_ids"] == 0
    audit.update(np.array([[0]]), np.array([[12]]), fold=1)
    result = audit.result()
    assert result["status"] == "FAIL"
    assert result["cross_fold_examples"] == [12]
