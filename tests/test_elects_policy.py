import numpy as np
import torch

from ptcr.elects_policy import (
    FrozenElectsStopping,
    _deterministic_stop_from_deltas,
    _EarlyRewardLoss,
    rollout_elects_stopping,
    train_elects_stopping,
)


def test_deterministic_stop_forces_horizon() -> None:
    deltas = np.array([[0.1, 0.2, 0.3], [0.6, 0.1, 0.1]], dtype=np.float32)
    np.testing.assert_array_equal(_deterministic_stop_from_deltas(deltas), [2, 0])


def test_early_reward_loss_finite() -> None:
    log_probs = torch.log_softmax(torch.randn(4, 3, 5), dim=-1)
    deltas = torch.sigmoid(torch.randn(4, 3))
    labels = torch.tensor([0, 1, 2, 3])
    loss = _EarlyRewardLoss(alpha=0.5, epsilon=10.0)(log_probs, deltas, labels)
    assert torch.isfinite(loss)


def test_train_and_rollout_smoke() -> None:
    posterior = np.zeros((32, 4, 3), dtype=np.float32)
    posterior[:, :, 0] = 0.7
    posterior[:, :, 1] = 0.2
    posterior[:, :, 2] = 0.1
    # Later cutoffs become more confident for half the samples.
    posterior[16:, -1, 0] = 0.2
    posterior[16:, -1, 1] = 0.7
    labels = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    fit = train_elects_stopping(
        posterior,
        labels,
        alpha=0.5,
        device=torch.device("cpu"),
        epochs=3,
        batch_size=16,
        hidden_dims=16,
        seed=0,
        patience=3,
    )
    decision = rollout_elects_stopping(posterior, fit, torch.device("cpu"))
    assert decision.stop_index.shape == (32,)
    assert decision.predictions.shape == (32,)
    assert set(np.unique(decision.stop_index)).issubset({0, 1, 2, 3})


def test_decision_head_bias_starts_late() -> None:
    model = FrozenElectsStopping(n_classes=5, hidden_dims=8)
    assert float(model.decision[0].bias.mean()) < -5.0
