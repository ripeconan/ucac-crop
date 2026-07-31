import numpy as np
import torch

from ptcr.train_catcrops_positive import _binary_auc, _counterfactual_prior_loss


def test_binary_auc_handles_order_and_ties() -> None:
    assert _binary_auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert _binary_auc(np.ones(4), np.array([0, 0, 1, 1])) == 0.5
    assert _binary_auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0


def test_counterfactual_prior_loss_upweights_true_rotations() -> None:
    labels = torch.tensor([0, 1])
    previous = torch.tensor([1, 1])  # first stable, second rotates
    factual = torch.tensor([[[3.0, 0.0]], [[0.0, 3.0]]])
    masked_good = factual.clone()
    masked_bad_rotation = masked_good.clone()
    masked_bad_rotation[1] = torch.tensor([[3.0, 0.0]])
    good_loss = _counterfactual_prior_loss(factual, masked_good, labels, previous)
    bad_loss = _counterfactual_prior_loss(factual, masked_bad_rotation, labels, previous)
    assert bad_loss > good_loss
