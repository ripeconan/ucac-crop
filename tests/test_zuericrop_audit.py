from pathlib import Path

import numpy as np

from ptcr.audit_zuericrop import audit_labels, audit_zuericrop, official_fold_summary


def test_zuericrop_label_audit_reconstructs_paper_selection(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "GT,LNF_code,1st_tier,2nd_tier,3rd_tier,4th_tier_ENG\n"
        "1,501,Vegetation,Field crops,SmallGrainCereal,SummerBarley\n"
        "2,502,Vegetation,Field crops,SmallGrainCereal,\n"
        "3,901,Undefined,,,Non agriculture\n",
        encoding="utf-8",
    )
    result = audit_labels(labels)
    assert result["rows"] == 3
    assert result["paper_selection_rows"] == 1
    assert result["paper_fine_classes"] == 1
    assert result["tiers"]["4th_tier_ENG"]["values"] == ["SummerBarley"]


def test_zuericrop_official_folds_apply_foreground_filter() -> None:
    fractions = np.array([1.0, 0.5, 0.9, 1.0, 0.0, 1.0, 1.0, 1.0, 0.89, 0.99])
    result = official_fold_summary(fractions)
    assert result["valid_samples"] == 7
    assert result["filtered_samples"] == 3
    assert result["folds"]["1"]["raw_test_samples"] == 2
    assert result["folds"]["1"]["valid_test_samples"] == 1


def test_zuericrop_hdf5_audit_runs_end_to_end(tmp_path: Path) -> None:
    import h5py

    hdf5 = tmp_path / "ZueriCrop.hdf5"
    with h5py.File(hdf5, "w", libver="latest") as handle:
        handle.create_dataset("data", data=np.ones((10, 2, 2, 2, 9), dtype=np.uint16))
        masks = np.ones((10, 2, 2, 1), dtype=np.uint8)
        masks[1, 0, 0, 0] = 0
        handle.create_dataset("gt", data=masks)
        handle.create_dataset("gt_instance", data=masks)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "GT,LNF_code,1st_tier,2nd_tier,3rd_tier,4th_tier_ENG\n"
        "1,501,Vegetation,Field crops,SmallGrainCereal,SummerBarley\n",
        encoding="utf-8",
    )
    result = audit_zuericrop(hdf5, labels, sample_count=10, seed=7)
    assert result["samples"] == 10
    assert result["datasets"]["data"]["shape"] == [10, 2, 2, 2, 9]
    assert result["official_protocol"]["valid_samples"] == 9
    leakage = result["official_protocol"]["instance_leakage_audit"]
    assert leakage["all_samples"]["cross_fold_instances"] == 1
    assert leakage["official_valid_samples"]["cross_fold_instances"] == 1
    assert result["sample_audit"]["observed_gt_values"] == [0, 1]
