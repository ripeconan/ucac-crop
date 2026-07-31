import math

import pytest

from ptcr.spatial_block_ltt_feasibility import minimum_zero_loss_calibration_units


def test_minimum_units_is_the_first_certifiable_integer() -> None:
    candidates, rho, delta = 21, 0.10, 0.05
    required = minimum_zero_loss_calibration_units(
        candidates, rho=rho, delta=delta
    )

    assert math.exp(-2 * required * rho**2) <= delta / candidates
    assert math.exp(-2 * (required - 1) * rho**2) > delta / candidates


@pytest.mark.parametrize(
    ("candidates", "rho", "delta"),
    [(0, 0.1, 0.05), (1, 0.0, 0.05), (1, 1.0, 0.05), (1, 0.1, 0.0)],
)
def test_minimum_units_rejects_invalid_inputs(
    candidates: int, rho: float, delta: float
) -> None:
    with pytest.raises(ValueError):
        minimum_zero_loss_calibration_units(candidates, rho=rho, delta=delta)
