import pytest
import torch

from ptcr.models import (
    FourierDateEmbedding,
    TemporalCNN,
    TemporalGRU,
    TemporalTransformer,
)


def test_temporal_transformer_accepts_empty_prefix() -> None:
    model = TemporalTransformer(
        input_channels=12,
        num_classes=7,
        d_model=32,
        heads=4,
        layers=1,
        feedforward=64,
    )
    data = torch.zeros(3, 5, 12)
    dates = torch.full((3, 5), -1)
    valid = torch.zeros(3, 5, dtype=torch.bool)
    assert model(data, dates, valid).shape == (3, 7)


@pytest.mark.parametrize(
    "model",
    [
        TemporalCNN(input_channels=12, num_classes=7, hidden=32, layers=2),
        TemporalGRU(input_channels=12, num_classes=7, hidden=32, layers=2),
    ],
)
def test_conventional_temporal_baselines_accept_empty_prefix(model: torch.nn.Module) -> None:
    data = torch.randn(3, 5, 12)
    dates = torch.full((3, 5), -1)
    valid = torch.zeros(3, 5, dtype=torch.bool)
    assert model(data, dates, valid).shape == (3, 7)


@pytest.mark.parametrize(
    "model",
    [
        TemporalCNN(input_channels=12, num_classes=7, hidden=32, layers=2),
        TemporalGRU(input_channels=12, num_classes=7, hidden=32, layers=2),
    ],
)
def test_masked_values_do_not_change_prediction(model: torch.nn.Module) -> None:
    model.eval()
    data = torch.randn(2, 6, 12)
    dates = torch.tensor([[5, 12, 20, -1, -1, -1], [2, 9, -1, -1, -1, -1]])
    valid = dates.ge(0)
    changed = data.clone()
    changed[~valid] = 1_000.0
    with torch.no_grad():
        expected = model(data, dates, valid)
        actual = model(changed, dates, valid)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "model",
    [
        TemporalTransformer(
            input_channels=12,
            num_classes=7,
            d_model=32,
            heads=4,
            layers=1,
            feedforward=64,
        ),
        TemporalCNN(input_channels=12, num_classes=7, hidden=32, layers=2),
        TemporalGRU(input_channels=12, num_classes=7, hidden=32, layers=2),
    ],
)
def test_appending_masked_future_steps_does_not_change_prediction(
    model: torch.nn.Module,
) -> None:
    model.eval()
    data = torch.randn(2, 4, 12)
    dates = torch.tensor([[5, 12, 20, -1], [2, 9, -1, -1]])
    valid = dates.ge(0)
    extra_data = torch.randn(2, 3, 12) * 1_000
    extra_dates = torch.full((2, 3), -1)
    with torch.no_grad():
        expected = model(data, dates, valid)
        actual = model(
            torch.cat([data, extra_data], dim=1),
            torch.cat([dates, extra_dates], dim=1),
            torch.cat([valid, extra_dates.ge(0)], dim=1),
        )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_fourier_dates_preserve_year_offset_and_support_signed_days() -> None:
    embedding = FourierDateEmbedding(output_dim=16)
    dates = torch.tensor([[-365, 0, 365]])
    encoded = embedding(dates)
    assert encoded.shape == (1, 3, 16)
    assert not torch.allclose(encoded[:, 0], encoded[:, 1])
    assert not torch.allclose(encoded[:, 1], encoded[:, 2])


@pytest.mark.parametrize(
    "model",
    [
        TemporalTransformer(
            input_channels=10,
            num_classes=4,
            d_model=32,
            heads=4,
            layers=1,
            feedforward=64,
            date_encoding="fourier",
        ),
        TemporalCNN(
            input_channels=10,
            num_classes=4,
            hidden=32,
            layers=1,
            date_encoding="fourier",
        ),
        TemporalGRU(
            input_channels=10,
            num_classes=4,
            hidden=32,
            layers=1,
            date_encoding="fourier",
        ),
    ],
)
def test_signed_date_models_ignore_padding(model: torch.nn.Module) -> None:
    model.eval()
    data = torch.randn(2, 5, 10)
    dates = torch.tensor([[-365, -100, 4, -32768, -32768], [-300, 20, -32768, -32768, -32768]])
    valid = dates.ne(-32768)
    changed = data.clone()
    changed[~valid] = 10_000.0
    with torch.no_grad():
        expected = model(data, dates, valid)
        actual = model(changed, dates, valid)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
