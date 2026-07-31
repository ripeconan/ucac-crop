import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from ptcr.evaluate_prohoc import _derive_depth_labels
from ptcr.prepare_prohoc import build_level_spec
from ptcr.prohoc import fuse_complementary_probabilities
from ptcr.train_leaf_baseline import _RemappedLabelsDataset


class _ToyDataset(Dataset):
    def __init__(self, labels: list[int]) -> None:
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return torch.zeros((1, 12)), torch.zeros(1), torch.tensor(self.labels[index])


def test_complementary_fusion_is_normalized_and_assigns_internal_mass() -> None:
    fine = np.array([[0.35, 0.15, 0.25, 0.25]], dtype=np.float32)
    coarse = np.array([[0.8, 0.2]], dtype=np.float32)
    fused = fuse_complementary_probabilities(
        [fine, coarse],
        [np.array([0, 0, 1, 1])],
        [np.array([3, 4, 5, 6]), np.array([1, 2])],
        node_count=7,
    )
    np.testing.assert_allclose(fused.sum(axis=1), 1.0)
    # Parent 0 has high coarse support but only half of the fine mass, so the
    # unexplained complementary probability is assigned to the parent node.
    np.testing.assert_allclose(fused[0, 1], 0.4)
    np.testing.assert_allclose(fused[0, 3:7], [0.28, 0.12, 0.05, 0.05])


def test_root_entropy_option_reserves_probability_for_root() -> None:
    fine = np.array([[0.5, 0.5]], dtype=np.float32)
    fused = fuse_complementary_probabilities(
        [fine],
        [],
        [np.array([1, 2])],
        node_count=3,
        root_beta=1.0,
    )
    assert 0 < fused[0, 0] < 1
    np.testing.assert_allclose(fused.sum(axis=1), 1.0)


def test_depth_calibration_rejects_unknown_validation_labels() -> None:
    with pytest.raises(ValueError, match="known validation leaf labels"):
        _derive_depth_labels(np.array([0, -1]), [np.array([0, 0])])


def test_absolute_hcat_partition_and_label_remapping() -> None:
    classes = ("3301010101", "3301010402", "3302000000")
    spec = build_level_spec(classes, 2)
    assert spec["level_nodes"] == ["3301000000", "3302000000"]
    assert spec["base_to_level"] == [0, 0, 1]

    dataset = _RemappedLabelsDataset(
        _ToyDataset([0, 2, -1]), np.asarray(spec["base_to_level"])
    )
    assert [int(dataset[index][2]) for index in range(3)] == [0, 1, -1]


def test_absolute_hcat_partition_rejects_terminal_padding() -> None:
    with pytest.raises(ValueError, match="do not reach"):
        build_level_spec(("3302000000", "3301010101"), 3)
