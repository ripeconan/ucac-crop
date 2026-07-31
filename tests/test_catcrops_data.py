import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ptcr.audit_catcrops_protocol import freeze_protocols
from ptcr.catcrops_data import (
    PADDING_DAY,
    PackedCatCropsDataset,
    build_catcrops_protocol,
    build_source_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.infer_catcrops_prefix_logits import main as infer_catcrops
from ptcr.train_catcrops_baseline import _verify_frozen_split
from ptcr.train_catcrops_baseline import main as train_catcrops


def _write_pack(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    samples = 16
    max_length = 4
    data = np.zeros((samples, max_length, 11), dtype=np.float16)
    dates = np.full((samples, max_length), PADDING_DAY, dtype=np.int16)
    lengths = np.full(samples, 4, dtype=np.int16)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int16)
    years = np.array([2022] * 8 + [2023] * 8, dtype=np.int16)
    regions = np.array([0, 0, 1, 1, 0, 0, 1, 1] * 2, dtype=np.uint8)
    # The first two target parcels repeat source keys and must be excludable.
    parcel_ids = np.array([10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 20, 21, 22, 23, 24, 25])
    for row in range(samples):
        data[row] = row
        dates[row] = [-365, -10, 0, 120]
    np.save(root / "data.npy", data)
    np.save(root / "dates.npy", dates)
    np.save(root / "lengths.npy", lengths)
    np.save(root / "labels.npy", labels)
    np.save(root / "years.npy", years)
    np.save(root / "regions.npy", regions)
    np.save(root / "parcel_ids.npy", parcel_ids)
    manifest = {
        "padding_day": PADDING_DAY,
        "features": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "CP"],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_catcrops_protocol_uses_only_source_year_for_validation(tmp_path: Path) -> None:
    root = _write_pack(tmp_path)
    protocol = build_catcrops_protocol(root, validation_fraction=0.25, seed=7)
    years = np.load(root / "years.npy")
    assert set(years[protocol.train_indices]) == {2022}
    assert set(years[protocol.validation_indices]) == {2022}
    assert set(years[protocol.test_indices]) == {2023}
    assert not set(protocol.train_indices) & set(protocol.validation_indices)
    assert len(protocol.split_sha256) == 64


def test_source_only_protocol_matches_frozen_source_partition(tmp_path: Path) -> None:
    root = _write_pack(tmp_path)
    full = build_catcrops_protocol(root, validation_fraction=0.25, seed=7)
    source = build_source_catcrops_protocol(root, validation_fraction=0.25, seed=7)
    np.testing.assert_array_equal(source.train_indices, full.train_indices)
    np.testing.assert_array_equal(source.validation_indices, full.validation_indices)
    assert source.classes == full.classes
    assert not hasattr(source, "test_indices")


def test_catcrops_protocol_can_exclude_repeated_target_parcels(tmp_path: Path) -> None:
    root = _write_pack(tmp_path)
    all_target = build_catcrops_protocol(root, target_mode="all")
    excluded = build_catcrops_protocol(root, target_mode="exclude_same_id")
    assert len(all_target.test_indices) == 8
    assert len(excluded.test_indices) == 6


def test_catcrops_protocol_records_singleton_source_stratum(tmp_path: Path) -> None:
    root = _write_pack(tmp_path)
    labels = np.load(root / "labels.npy")
    labels[:8] = [0, 0, 0, 1, 1, 1, 1, 1]
    np.save(root / "labels.npy", labels)
    protocol = build_catcrops_protocol(root, validation_fraction=0.25)
    assert protocol.train_only_source_strata == ((1, 0, 1),)
    assert 2 in protocol.train_indices
    assert 2 not in protocol.validation_indices


def test_catcrops_protocol_freezer_writes_distinct_target_splits(tmp_path: Path) -> None:
    root = _write_pack(tmp_path / "pack")
    output = tmp_path / "protocol"
    result = freeze_protocols(root, output)
    assert result["protocols"]["all"]["target_test_samples"] == 8
    assert result["protocols"]["exclude_same_id"]["target_test_samples"] == 6
    assert result["protocols"]["all"]["train_only_source_strata"] == []
    assert len(result["run_grid"]) == 4
    assert (output / "_SUCCESS").read_text(encoding="utf-8") == "ok\n"


def test_catcrops_training_rejects_mismatched_frozen_split(tmp_path: Path) -> None:
    root = _write_pack(tmp_path / "pack")
    protocol = build_catcrops_protocol(root, target_mode="all")
    wrong = tmp_path / "wrong.npz"
    np.savez_compressed(
        wrong,
        train=protocol.train_indices[:-1],
        validation=protocol.validation_indices,
        target_test=protocol.test_indices,
    )
    with pytest.raises(ValueError, match="does not match all: train"):
        _verify_frozen_split(wrong, protocol)


def test_catcrops_dataset_separates_history_and_feature_protocols(tmp_path: Path) -> None:
    root = _write_pack(tmp_path)
    protocol = build_catcrops_protocol(root)
    row = protocol.test_indices[:1]
    current = PackedCatCropsDataset(
        root, row, protocol.classes, history="current_year", features="s2"
    )
    two_year = PackedCatCropsDataset(
        root, row, protocol.classes, history="two_year", features="s2_cp"
    )
    current_data, current_dates, _ = current[0]
    history_data, history_dates, _ = two_year[0]
    assert current_data.shape == (2, 10)
    torch.testing.assert_close(current_dates, torch.tensor([0, 120]))
    assert history_data.shape == (4, 11)
    torch.testing.assert_close(history_dates, torch.tensor([-365, -10, 0, 120]))


def test_catcrops_collate_preserves_signed_dates_and_padding(tmp_path: Path) -> None:
    root = _write_pack(tmp_path)
    protocol = build_catcrops_protocol(root)
    dataset = PackedCatCropsDataset(
        root, protocol.test_indices[:2], protocol.classes, history="two_year"
    )
    data, dates, labels = collate_catcrops_sequences([dataset[0], dataset[1]])
    assert data.shape == (2, 4, 10)
    assert dates.min().item() == -365
    assert labels.dtype == torch.long


def test_catcrops_training_entrypoint_completes_cpu_smoke(tmp_path: Path, monkeypatch) -> None:
    root = _write_pack(tmp_path / "pack")
    protocol = tmp_path / "protocol"
    frozen = freeze_protocols(root, protocol)
    output = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ptcr-train-catcrops",
            "--packed-root",
            str(root),
            "--split-file",
            str(protocol / "split_exclude_same_id.npz"),
            "--output",
            str(output),
            "--history",
            "two_year",
            "--target-mode",
            "exclude_same_id",
            "--model",
            "gru",
            "--seed",
            "7",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--d-model",
            "8",
            "--layers",
            "1",
            "--device",
            "cpu",
        ],
    )
    train_catcrops()
    assert (output / "best.pt").exists()
    assert (output / "split_indices.npz").exists()
    assert (output / "prefix_metrics.json").exists()
    completion = json.loads((output / "completion.json").read_text(encoding="utf-8"))
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["seed"] == 7
    assert config["split_seed"] == 42
    assert len(completion["checkpoint_sha256"]) == 64
    assert (
        completion["split_artifact_sha256"]
        == frozen["protocols"]["exclude_same_id"]["artifact_sha256"]
    )
    assert (output / "_SUCCESS").read_text(encoding="utf-8") == "ok\n"


def test_catcrops_logit_export_reuses_one_checkpoint_for_both_target_views(
    tmp_path: Path, monkeypatch
) -> None:
    root = _write_pack(tmp_path / "pack")
    protocol = tmp_path / "protocol"
    freeze_protocols(root, protocol)
    run = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ptcr-train-catcrops",
            "--packed-root",
            str(root),
            "--split-file",
            str(protocol / "split_exclude_same_id.npz"),
            "--output",
            str(run),
            "--history",
            "current_year",
            "--target-mode",
            "exclude_same_id",
            "--model",
            "gru",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--d-model",
            "8",
            "--layers",
            "1",
            "--device",
            "cpu",
        ],
    )
    train_catcrops()
    output = tmp_path / "logits"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ptcr-infer-catcrops",
            "--run-dir",
            str(run),
            "--output",
            str(output),
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ],
    )
    infer_catcrops()
    logits = np.load(output / "target_test_logits.npy")
    mask = np.load(output / "target_exclude_same_id_mask.npy")
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert logits.shape == (8, 12, 2)
    assert mask.tolist() == [False, False, True, True, True, True, True, True]
    assert metadata["target_test_samples"] == 8
    assert metadata["target_exclude_same_id_samples"] == 6
    assert (output / "_SUCCESS").read_text(encoding="utf-8") == "ok\n"
