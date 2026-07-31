import numpy as np

from ptcr.presto_data import PRESTO_NDVI_INDEX, to_presto_monthly


def test_monthly_adapter_chooses_lowest_red_reflectance() -> None:
    observations = np.zeros((3, 13), dtype=np.float32)
    observations[0, 3], observations[0, 7] = 0.3, 0.7
    observations[1, 3], observations[1, 7] = 0.1, 0.5
    observations[2, 3], observations[2, 7] = 0.2, 0.4
    inputs, mask = to_presto_monthly(observations, np.array([10, 20, 50]))
    assert inputs[0, 4] == 0.1
    assert np.isclose(inputs[0, PRESTO_NDVI_INDEX], 2 / 3)
    assert not mask[0, PRESTO_NDVI_INDEX]
    assert not mask[1, PRESTO_NDVI_INDEX]
    assert mask[2].all()
