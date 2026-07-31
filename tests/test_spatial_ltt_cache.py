import numpy as np
import pytest

from ptcr.spatial_ltt_cache import (
    _fixed_grid_blocks,
    _grid_index,
    _paired_spatial_block_bootstrap,
)


def test_fixed_grid_blocks_use_frozen_origin_and_floor_negative_coordinates() -> None:
    xy = np.array([[0.0, 9_999.0], [10_001.0, -1.0], [-10_001.0, 20_000.0]])
    blocks = _fixed_grid_blocks(xy, 10_000)

    np.testing.assert_array_equal(blocks, [[0, 0], [1, -1], [-2, 2]])


def test_paired_spatial_bootstrap_resamples_blocks_and_preserves_constant_delta() -> None:
    delta = np.full(12, 0.03)
    blocks = np.repeat(np.column_stack([np.arange(6), np.zeros(6, dtype=int)]), 2, axis=0)
    result = _paired_spatial_block_bootstrap(
        delta,
        blocks,
        n_bootstrap=101,
        seed=7,
        min_blocks_for_ci=3,
    )

    assert result["n_blocks"] == 6
    assert result["delta_aucst_mean"] == pytest.approx(0.03)
    assert result["delta_aucst_ci95"] == pytest.approx([0.03, 0.03])
    assert result["ci_excludes_zero"] is True


def test_spatial_bootstrap_suppresses_ci_when_too_few_blocks() -> None:
    result = _paired_spatial_block_bootstrap(
        np.array([0.1, -0.1]),
        np.array([[0, 0], [1, 0]]),
        min_blocks_for_ci=3,
    )

    assert result["ci_reported"] is False
    assert result["delta_aucst_ci95"] is None


def test_grid_index_handles_selected_value_and_root_fallback() -> None:
    grid = np.array([0.05, 0.10, 0.15])
    assert _grid_index(grid, 0.1, "theta") == 1
    assert _grid_index(grid, "ROOT_fallback", "theta") is None
    with pytest.raises(ValueError):
        _grid_index(grid, 0.2, "theta")
