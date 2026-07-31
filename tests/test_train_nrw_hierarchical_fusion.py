import numpy as np
import torch

from ptcr.train_nrw_hierarchical_fusion import (
    QualityAwareHierarchicalFusionGRU,
    _loss,
)


def test_hierarchical_fusion_shapes_and_loss_are_finite():
    mapping = torch.tensor([0, 0, 1, 1])
    model = QualityAwareHierarchicalFusionGRU(23, 4, mapping, groups=2, hidden_dim=8)
    inputs = torch.randn(5, 12, 23)
    inputs[..., 10] = 1.0
    inputs[..., 19:23] = 1.0
    leaf, group = model(inputs)
    assert leaf.shape == (5, 12, 4)
    assert group.shape == (5, 12, 2)
    loss = _loss(leaf, group, torch.tensor([0, 1, 2, 3, 0]), mapping)
    assert torch.isfinite(loss)


def test_missing_s1_values_are_suppressed_by_availability_gate():
    torch.manual_seed(1)
    mapping = torch.tensor([0, 0, 1, 1])
    model = QualityAwareHierarchicalFusionGRU(23, 4, mapping, groups=2, hidden_dim=8)
    first = torch.zeros(2, 3, 23)
    second = first.clone()
    second[..., 11:19] = 1000.0
    # S1 presence flags remain zero in both inputs.
    leaf_a, group_a = model(first)
    leaf_b, group_b = model(second)
    assert torch.allclose(leaf_a, leaf_b)
    assert torch.allclose(group_a, group_b)
