import torch

from ptcr.positive_backbones import _catcrops_to_presto_monthly


def test_catcrops_to_presto_monthly_uses_only_valid_prefix() -> None:
    data = torch.zeros(2, 4, 11)
    data[..., :10] = 2_000.0
    data[..., 10] = torch.tensor([[50.0, 10.0, 1.0, 1.0], [20.0, 30.0, 1.0, 1.0]])
    data[:, :, 6] = 4_000.0
    dates = torch.tensor([[5, 20, 70, 120], [35, 50, 80, 140]])
    valid = torch.tensor([[True, True, False, False], [True, True, True, False]])
    changed = data.clone()
    changed[~valid] = 100_000.0
    expected, expected_mask = _catcrops_to_presto_monthly(data, dates, valid)
    actual, actual_mask = _catcrops_to_presto_monthly(changed, dates, valid)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_mask, expected_mask)
    assert not expected_mask[0, 0, 2:12].any()
    assert expected_mask[0, 2, 2:12].all()
    # The lower-cloud observation (day 20) is selected in month one.
    torch.testing.assert_close(expected[0, 0, 2:12], data[0, 1, :10] / 10_000.0)
