from __future__ import annotations

import numpy as np
import torch

from ptcr.confusion_tree import FlatLabelTree
from ptcr.first_passage_representation import TreeBranchLayout, first_passage_objective
from ptcr.train_catcrops_first_passage import pilot_partition


def _toy_tree() -> FlatLabelTree:
    # ROOT(0) -> top(1) -> groups(2,3) -> leaves(4..7).
    parent = np.asarray([-1, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    children = (
        (1,),
        (2, 3),
        (4, 5),
        (6, 7),
        (),
        (),
        (),
        (),
    )
    descendants = np.asarray(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=bool,
    )
    return FlatLabelTree(
        n_classes=4,
        n_nodes=8,
        parent=parent,
        children=children,
        descendants=descendants,
        information_coverage=np.asarray([0, 0, 0.5, 0.5, 1, 1, 1, 1], dtype=np.float32),
        leaf_indices=np.asarray([4, 5, 6, 7], dtype=np.int32),
    )


def test_branch_margin_detects_wrong_sibling_path() -> None:
    layout = TreeBranchLayout(_toy_tree())
    posterior = torch.tensor(
        [
            [[0.80, 0.10, 0.05, 0.05]],
            [[0.05, 0.05, 0.80, 0.10]],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 0])
    margins, active, gains = layout.branch_margins(posterior, labels)
    assert active[0].sum().item() == 2
    assert torch.all(margins[0, 0, active[0]] > 0)
    assert margins[1, 0, 0] < 0
    assert torch.all(gains[0, active[0]] > 0)


def test_first_passage_penalizes_one_bad_early_crossing() -> None:
    layout = TreeBranchLayout(_toy_tree())
    stable = torch.tensor(
        [[[0.55, 0.25, 0.10, 0.10], [0.70, 0.20, 0.05, 0.05], [0.85, 0.10, 0.03, 0.02]]]
    )
    early_wrong = torch.tensor(
        [[[0.05, 0.05, 0.80, 0.10], [0.70, 0.20, 0.05, 0.05], [0.85, 0.10, 0.03, 0.02]]]
    )
    labels = torch.tensor([0])
    fractions = torch.tensor([0.25, 0.50, 1.00])
    good = first_passage_objective(stable, labels, layout, cutoff_fractions=fractions)
    bad = first_passage_objective(early_wrong, labels, layout, cutoff_fractions=fractions)
    assert bad.first_passage > good.first_passage
    assert bad.negative_margin_rate > good.negative_margin_rate
    assert good.soft_information > bad.soft_information


def test_reversal_term_detects_lost_true_branch_margin() -> None:
    layout = TreeBranchLayout(_toy_tree())
    improving = torch.tensor(
        [[[0.55, 0.25, 0.10, 0.10], [0.75, 0.15, 0.05, 0.05]]]
    )
    deteriorating = improving.flip(dims=(1,))
    labels = torch.tensor([0])
    fractions = torch.tensor([0.5, 1.0])
    good = first_passage_objective(improving, labels, layout, cutoff_fractions=fractions)
    bad = first_passage_objective(deteriorating, labels, layout, cutoff_fractions=fractions)
    assert good.reversal == 0
    assert bad.reversal > 0


def test_first_passage_objective_has_finite_gradients() -> None:
    layout = TreeBranchLayout(_toy_tree())
    logits = torch.randn(3, 3, 4, requires_grad=True)
    posterior = logits.softmax(dim=-1)
    result = first_passage_objective(
        posterior,
        torch.tensor([0, 1, 3]),
        layout,
        cutoff_fractions=torch.tensor([0.25, 0.5, 1.0]),
    )
    result.loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_pilot_partition_is_disjoint_complete_and_deterministic() -> None:
    indices = np.arange(101, dtype=np.int64)
    left, right = pilot_partition(indices, seed=17, selection_fraction=0.5)
    left_again, right_again = pilot_partition(indices, seed=17, selection_fraction=0.5)
    assert np.array_equal(left, left_again)
    assert np.array_equal(right, right_again)
    assert not np.intersect1d(left, right).size
    assert np.array_equal(np.sort(np.concatenate((left, right))), indices)
