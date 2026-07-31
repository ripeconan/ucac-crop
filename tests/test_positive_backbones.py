import numpy as np
import pytest
import torch

from ptcr.confusion_tree import build_confusion_tree
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.positive_backbones import build_positive_backbone


def _layout() -> TreeBranchLayout:
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(40, 4, 4))
    logits -= logits.max(axis=-1, keepdims=True)
    posterior = np.exp(logits)
    posterior /= posterior.sum(axis=-1, keepdims=True)
    labels = np.repeat(np.arange(4), 10)
    return TreeBranchLayout(build_confusion_tree(posterior, labels))


@pytest.mark.parametrize(
    "model_name",
    [
        "context_transformer",
        "delta_tree_gru",
        "phase_leaf",
        "phase_tree",
        "conflict_phase_tree",
        "rotation_gate_tree",
        "prior_revision_transformer",
        "transition_prior_revision_transformer",
        "phenology_energy_transformer",
        "multiscale_dynamics_transformer",
        "counterfactual_prior_transformer",
    ],
)
@pytest.mark.parametrize("use_context", [False, True])
def test_positive_backbones_are_prefix_safe(model_name: str, use_context: bool) -> None:
    model = build_positive_backbone(
        model_name,
        input_channels=11,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=use_context,
        history="current_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    model.eval()
    data = torch.randn(3, 7, 11)
    data[..., 10] = 25.0
    dates = torch.tensor(
        [
            [3, 20, 55, 90, -32768, -32768, -32768],
            [4, 40, 80, -32768, -32768, -32768, -32768],
            [10, 50, 100, 150, 200, -32768, -32768],
        ]
    )
    valid = dates.ne(-32768)
    context = torch.tensor([[1.0, 2.0, 110.0, 4.0, 1.0]] * len(data), dtype=torch.float32)
    changed = data.clone()
    changed[~valid] = 10_000.0
    with torch.no_grad():
        expected = model(data, dates, valid, context)
        actual = model(changed, dates, valid, context)
    assert expected.shape == (3, 4)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_two_season_phase_tree_backpropagates() -> None:
    model = build_positive_backbone(
        "phase_tree",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="two_year",
        d_model=32,
        layers=2,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    data = torch.randn(2, 6, 10)
    dates = torch.tensor([[-330, -180, -20, 10, 70, 140], [-300, -10, 20, 90, 180, 240]])
    context = torch.tensor([[2.0, 3.0, 90.0, 2.0, 1.0]] * 2)
    logits = model(data, dates, torch.ones_like(dates, dtype=torch.bool), context)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3])).backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_conflict_prior_has_a_strict_context_budget() -> None:
    model = build_positive_backbone(
        "conflict_phase_tree",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="current_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    model.eval()
    data = torch.randn(1, 5, 10).expand(2, -1, -1).clone()
    dates = torch.tensor([[10, 50, 100, 150, 200]]).expand(2, -1)
    valid = torch.ones_like(dates, dtype=torch.bool)
    context = torch.tensor([[1.0, 2.0, 110.0, 4.0, 1.0], [3.0, 4.0, 300.0, 12.0, 2.0]])
    with torch.no_grad():
        logits = model(data, dates, valid, context)
    # Each sample-specific prior contribution lies in [-2, 2], so context can
    # move any class logit by at most four even before training.
    assert torch.max(torch.abs(logits[0] - logits[1])).item() <= 4.0 + 1e-6


def test_rotation_gate_exposes_a_trainable_source_auxiliary() -> None:
    model = build_positive_backbone(
        "rotation_gate_tree",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="current_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    data = torch.randn(3, 5, 10)
    dates = torch.tensor([[10, 50, 100, 150, 200]]).expand(3, -1)
    context = torch.tensor(
        [
            [1.0, 2.0, 110.0, 4.0, 1.0],
            [3.0, 4.0, 300.0, 12.0, 2.0],
            [0.0, 1.0, 90.0, 2.0, 1.0],
        ]
    )
    logits, rotation_logit, known = model.forward_with_auxiliary(
        data, dates, torch.ones_like(dates, dtype=torch.bool), context
    )
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3, 1]))
    loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
        rotation_logit[:2], torch.tensor([0.0, 1.0])
    )
    loss.backward()
    assert logits.shape == (3, 4)
    assert rotation_logit.shape == (3,)
    torch.testing.assert_close(known, torch.tensor([1.0, 1.0, 0.0]))
    assert model.override_gate[-1].weight.grad is not None


@pytest.mark.parametrize("model_name", ["year_delta_leaf", "year_delta_tree"])
def test_cross_year_delta_models_are_prefix_safe(model_name: str) -> None:
    model = build_positive_backbone(
        model_name,
        input_channels=11,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=False,
        history="two_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    model.eval()
    data = torch.randn(2, 8, 11)
    data[..., 10] = 20.0
    dates = torch.tensor(
        [
            [-350, -250, -100, -10, 15, 80, 160, -32768],
            [-330, -200, -20, 25, 100, 220, -32768, -32768],
        ]
    )
    valid = dates.ne(-32768)
    context = torch.zeros(2, 5)
    changed = data.clone()
    changed[~valid] = 10000.0
    with torch.no_grad():
        expected = model(data, dates, valid, context)
        actual = model(changed, dates, valid, context)
    assert expected.shape == (2, 4)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)


def test_cross_year_augmented_transformer_is_prefix_safe() -> None:
    model = build_positive_backbone(
        "year_delta_transformer",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="two_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    model.eval()
    data = torch.randn(2, 7, 10)
    dates = torch.tensor(
        [[-330, -180, -20, 10, 70, 140, -32768], [-300, -10, 20, 90, 180, -32768, -32768]]
    )
    valid = dates.ne(-32768)
    context = torch.tensor([[2.0, 3.0, 90.0, 2.0, 1.0]] * 2)
    changed = data.clone()
    changed[~valid] = 10000.0
    with torch.no_grad():
        expected = model(data, dates, valid, context)
        actual = model(changed, dates, valid, context)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)


def test_prior_revision_posterior_is_normalized_and_factorized() -> None:
    model = build_positive_backbone(
        "prior_revision_transformer",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="two_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    data = torch.randn(3, 6, 10)
    dates = torch.tensor([[-300, -20, 10, 70, 140, 220]]).expand(3, -1)
    context = torch.tensor(
        [
            [1.0, 2.0, 110.0, 4.0, 1.0],
            [3.0, 4.0, 300.0, 12.0, 2.0],
            [0.0, 1.0, 90.0, 2.0, 1.0],
        ]
    )
    logits, revision_logit, known = model.forward_with_auxiliary(
        data, dates, torch.ones_like(dates, dtype=torch.bool), context
    )
    probability = logits.exp()
    torch.testing.assert_close(probability.sum(dim=-1), torch.ones(3))
    torch.testing.assert_close(
        probability[:2].gather(1, torch.tensor([[0], [2]])).squeeze(1),
        1.0 - torch.sigmoid(revision_logit[:2]),
    )
    torch.testing.assert_close(known, torch.tensor([1.0, 1.0, 0.0]))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3, 1])).backward()
    assert model.revision_gate[-1].weight.grad is not None


def test_transition_prior_only_changes_replacement_distribution() -> None:
    model = build_positive_backbone(
        "transition_prior_revision_transformer",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="current_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    data = torch.randn(2, 5, 10)
    dates = torch.tensor([[10, 50, 100, 150, 200]]).expand(2, -1)
    context = torch.tensor([[1.0, 2.0, 110.0, 4.0, 1.0], [3.0, 2.0, 110.0, 4.0, 1.0]])
    logits, revision_logit, _ = model.forward_with_auxiliary(
        data, dates, torch.ones_like(dates, dtype=torch.bool), context
    )
    probability = logits.exp()
    previous_probability = probability.gather(1, torch.tensor([[0], [2]])).squeeze(1)
    torch.testing.assert_close(previous_probability, 1.0 - revision_logit.sigmoid())
    torch.nn.functional.cross_entropy(logits, torch.tensor([2, 1])).backward()
    assert model.transition_prior.weight.grad is not None


def test_phenology_energy_branch_starts_as_matched_transformer_and_learns() -> None:
    model = build_positive_backbone(
        "phenology_energy_transformer",
        input_channels=10,
        num_classes=4,
        layout=_layout(),
        context_mean=(100.0, 5.0),
        context_std=(20.0, 2.0),
        use_context=True,
        history="current_year",
        d_model=32,
        layers=1,
        heads=4,
        feedforward=64,
        dropout=0.0,
    )
    data = torch.randn(3, 6, 10)
    dates = torch.tensor([[5, 30, 60, 100, -32768, -32768]]).expand(3, -1)
    valid = dates.ne(-32768)
    context = torch.tensor([[1.0, 2.0, 100.0, 3.0, 1.0]] * 3)
    changed = data.clone()
    changed[~valid] = 10000.0
    model.eval()
    with torch.no_grad():
        expected = model(data, dates, valid, context)
        actual = model(changed, dates, valid, context)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)
    logits = model(data, dates, valid, context)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2])).backward()
    assert model.phenology_scale.grad is not None
