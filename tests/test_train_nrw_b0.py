import numpy as np

from ptcr.train_nrw_b0 import CompactGRU, feature_tensor, normalize_train_only


def test_feature_arms_and_train_only_normalization_shapes():
    packed = {
        "s2": np.zeros((3, 2, 12, 11), dtype=np.float32),
        "s1": np.zeros((3, 2, 12, 12), dtype=np.float32),
    }
    packed["s2"][0, ..., 0] = 10
    packed["s2"][1:, ..., 0] = 1000
    s2, continuous, _ = feature_tensor(packed, "s2")
    normalized, mean, std = normalize_train_only(s2, np.array([True, False, False]), continuous)
    assert s2.shape[-1] == 11
    assert mean[0] == 10
    assert std[0] >= 1e-6
    assert np.isfinite(normalized).all()
    fused, fused_continuous, _ = feature_tensor(packed, "s2s1")
    assert fused.shape[-1] == 23
    assert fused_continuous == list(range(10)) + list(range(11, 19))


def test_compact_gru_emits_every_cutoff():
    import torch
    model = CompactGRU(input_dim=23, classes=7, hidden_dim=16)
    output = model(torch.zeros(4, 12, 23))
    assert output.shape == (4, 12, 7)
