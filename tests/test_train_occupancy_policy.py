import numpy as np
import pytest
import torch

from ptcr.train_occupancy_policy import OccupancyPolicy, _hard_trajectory_from_logits


class _TinyHierarchy:
    parent = np.asarray([-1, 0, 0], dtype=np.int64)
    descendants = np.asarray([[True, True], [True, False], [False, True]], dtype=bool)
    information_coverage = np.asarray([0.0, 1.0, 1.0], dtype=np.float32)


def test_cached_logit_rollout_matches_one_hot_reference() -> None:
    rng = np.random.default_rng(41)
    samples, cutoffs, nodes = 13, 5, 7
    logits = rng.normal(size=(samples, cutoffs, nodes)).astype(np.float32)
    information = rng.random(nodes).astype(np.float32)
    subtree = np.triu(np.ones((nodes, nodes), dtype=np.float32))
    subtree[0] = 1.0
    bias = 0.6

    expected = np.empty((samples, cutoffs), dtype=np.int32)
    held = np.zeros(samples, dtype=np.int64)
    eye = np.eye(nodes, dtype=np.float32)
    for cutoff in range(cutoffs):
        score = logits[:, cutoff] - bias * information[None, :]
        reachable = eye[held] @ subtree
        held = np.where(reachable >= 0.5, score, -np.inf).argmax(axis=1)
        expected[:, cutoff] = held

    np.testing.assert_array_equal(
        _hard_trajectory_from_logits(logits, information, subtree, bias),
        expected,
    )


def test_publish_logits_accepts_fixed_posterior_temperature() -> None:
    torch.manual_seed(2)
    policy = OccupancyPolicy(_TinyHierarchy(), d_model=4, d_hidden=3)
    features = torch.randn(5, 4)
    raw = policy.publish_logits(features)
    scaled = policy.publish_logits(features, posterior_temperature=2.0)
    assert raw.shape == scaled.shape == (5, 3)
    assert not torch.equal(raw, scaled)
    with pytest.raises(ValueError):
        policy.publish_logits(features, posterior_temperature=0.0)


def test_publish_logits_accepts_target_logit_bias() -> None:
    torch.manual_seed(3)
    policy = OccupancyPolicy(_TinyHierarchy(), d_model=4, d_hidden=3)
    features = torch.randn(5, 4)
    raw = policy.publish_logits(features)
    biased = policy.publish_logits(features, posterior_logit_bias=torch.tensor([-0.5, 0.5]))
    assert raw.shape == biased.shape == (5, 3)
    assert not torch.equal(raw, biased)
    with pytest.raises(ValueError, match="shape"):
        policy.publish_logits(features, posterior_logit_bias=torch.zeros(3))
