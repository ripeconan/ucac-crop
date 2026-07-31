import numpy as np
import pytest

from ptcr.eval_zuericrop_prefixes import (
    equal_width_prefix_auc,
    normalized_cutoff_indices,
)


def test_normalized_cutoffs_are_unique_and_end_at_full_sequence() -> None:
    indices = normalized_cutoff_indices(71, 12)
    assert indices.tolist() == [5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 70]
    assert len(np.unique(indices)) == 12


def test_cutoff_count_cannot_exceed_sequence() -> None:
    with pytest.raises(ValueError):
        normalized_cutoff_indices(3, 4)


def test_equal_width_auc_is_the_frozen_right_edge_mean() -> None:
    assert equal_width_prefix_auc([0.0, 0.5, 1.0]) == pytest.approx(0.5)
