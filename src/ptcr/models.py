"""Strong, intentionally conventional leaf-classification baselines."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn


class FourierDateEmbedding(nn.Module):
    """Continuous encoding for signed dates spanning previous and current years.

    Annual harmonics alone would map the same calendar day in adjacent years to
    the same vector.  The signed linear term and the two-year harmonic preserve
    the year offset required by CatCrops' two-year-history protocol.
    """

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        periods = torch.tensor((7.0, 30.4375, 91.3125, 365.25, 730.5))
        self.register_buffer("periods", periods, persistent=False)
        self.projection = nn.Linear(1 + 2 * len(periods), output_dim)

    def forward(self, dates: torch.Tensor) -> torch.Tensor:
        values = dates.to(dtype=torch.float32)
        angles = 2.0 * torch.pi * values[..., None] / self.periods
        features = torch.cat(
            [values[..., None] / 365.25, torch.sin(angles), torch.cos(angles)], dim=-1
        )
        return self.projection(features)


def _date_features(
    embedding: nn.Module,
    encoding: str,
    dates: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if encoding == "calendar":
        indices = dates.masked_fill(~valid, 366).clamp(min=0, max=366)
        return embedding(indices)
    if encoding == "fourier":
        signed_dates = dates.masked_fill(~valid, 0)
        return embedding(signed_dates)
    raise ValueError(f"unknown date encoding: {encoding}")


def _build_date_embedding(encoding: str, output_dim: int) -> nn.Module:
    if encoding == "calendar":
        # Keep this module directly under ``date_embedding`` so existing Stage
        # 0 checkpoint keys remain loadable without migration.
        return nn.Embedding(367, output_dim, padding_idx=366)
    if encoding == "fourier":
        return FourierDateEmbedding(output_dim)
    raise ValueError(f"unknown date encoding: {encoding}")


class _TemporalConvBlock(nn.Module):
    """A temporal convolution whose normalization cannot see padded length."""

    def __init__(self, hidden: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(
            hidden, hidden, kernel_size, padding=kernel_size // 2
        )
        self.normalization = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.convolution(values).transpose(1, 2)
        values = self.normalization(values)
        values = self.dropout(nn.functional.gelu(values))
        return values.transpose(1, 2)


class TemporalTransformer(nn.Module):
    """Transformer over irregular observations with an explicit day embedding."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
        date_encoding: str = "calendar",
    ) -> None:
        super().__init__()
        self.date_encoding = date_encoding
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, d_model)
        self.date_embedding = _build_date_embedding(date_encoding, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d_model, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.input_projection(self.input_norm(data))
        tokens = tokens + _date_features(
            self.date_embedding, self.date_encoding, dates, valid
        )
        cls = self.cls_token.expand(data.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        padding_mask = torch.cat(
            [torch.zeros((data.shape[0], 1), dtype=torch.bool, device=data.device), ~valid],
            dim=1,
        )
        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        return self.head(encoded[:, 0])


class TemporalCNN(nn.Module):
    """Mask-aware TempCNN baseline with explicit calendar-day embeddings."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        hidden: int = 128,
        layers: int = 3,
        kernel_size: int = 5,
        dropout: float = 0.2,
        date_encoding: str = "calendar",
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.date_encoding = date_encoding
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, hidden)
        self.date_embedding = _build_date_embedding(date_encoding, hidden)
        self.blocks = nn.ModuleList(
            [_TemporalConvBlock(hidden, kernel_size, dropout) for _ in range(layers)]
        )
        self.empty_token = nn.Parameter(torch.zeros(1, hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, num_classes))
        nn.init.trunc_normal_(self.empty_token, std=0.02)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        mask = valid[:, None, :]
        tokens = self.input_projection(self.input_norm(data))
        tokens = (
            tokens
            + _date_features(self.date_embedding, self.date_encoding, dates, valid)
        ).transpose(1, 2)
        tokens = tokens.masked_fill(~mask, 0.0)
        for block in self.blocks:
            residual = tokens
            tokens = block(tokens).masked_fill(~mask, 0.0)
            tokens = (tokens + residual).masked_fill(~mask, 0.0)
        counts = valid.sum(dim=1, keepdim=True)
        pooled = tokens.sum(dim=2) / counts.clamp_min(1)
        pooled = torch.where(counts > 0, pooled, self.empty_token.expand(len(data), -1))
        return self.head(pooled)


class TemporalGRU(nn.Module):
    """GRU baseline over irregular observations with a learned empty-prefix state."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        hidden: int = 128,
        layers: int = 2,
        dropout: float = 0.2,
        date_encoding: str = "calendar",
    ) -> None:
        super().__init__()
        self.date_encoding = date_encoding
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, hidden)
        self.date_embedding = _build_date_embedding(date_encoding, hidden)
        self.start_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.gru = nn.GRU(
            hidden,
            hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, num_classes))
        nn.init.trunc_normal_(self.start_token, std=0.02)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.input_projection(self.input_norm(data))
        tokens = tokens + _date_features(
            self.date_embedding, self.date_encoding, dates, valid
        )
        tokens = tokens.masked_fill(~valid[:, :, None], 0.0)
        start = self.start_token.expand(data.shape[0], -1, -1)
        encoded, _ = self.gru(torch.cat([start, tokens], dim=1))
        last = valid.sum(dim=1).clamp(min=0, max=data.shape[1])
        pooled = encoded[torch.arange(len(data), device=data.device), last]
        return self.head(pooled)


def build_leaf_model(
    model_name: str,
    input_channels: int,
    num_classes: int,
    d_model: int = 128,
    layers: int = 3,
    heads: int = 8,
    feedforward: int = 512,
    dropout: float = 0.1,
    kernel_size: int = 5,
    date_encoding: str = "calendar",
) -> nn.Module:
    """Construct a leaf baseline from a serializable experiment config."""
    if model_name == "transformer":
        return TemporalTransformer(
            input_channels=input_channels,
            num_classes=num_classes,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
            date_encoding=date_encoding,
        )
    if model_name == "tempcnn":
        return TemporalCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            hidden=d_model,
            layers=layers,
            kernel_size=kernel_size,
            dropout=dropout,
            date_encoding=date_encoding,
        )
    if model_name == "gru":
        return TemporalGRU(
            input_channels=input_channels,
            num_classes=num_classes,
            hidden=d_model,
            layers=layers,
            dropout=dropout,
            date_encoding=date_encoding,
        )
    raise ValueError(f"unknown leaf model: {model_name}")


class PrestoCropClassifier(nn.Module):
    """Official pretrained Presto encoder plus a linear crop head."""

    def __init__(
        self,
        num_classes: int,
        eurocrops_ssl_source: Path,
        eurocropsml_source: Path,
        pretrained_weights: Path,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        for source in (eurocropsml_source, eurocrops_ssl_source):
            if str(source) not in sys.path:
                sys.path.insert(0, str(source))
        from eurocropsssl.models.presto_modules.presto import Presto

        pretrained = Presto.construct()
        state = torch.load(pretrained_weights, map_location="cpu", weights_only=True)
        pretrained.load_state_dict(state)
        self.encoder = pretrained.encoder
        self.head = nn.Linear(128, num_classes)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            self.encoder.requires_grad_(False)

    def forward(
        self, inputs: torch.Tensor, mask: torch.Tensor, centers: torch.Tensor
    ) -> torch.Tensor:
        dynamic_world = torch.full(
            inputs.shape[:2], 9, dtype=torch.long, device=inputs.device
        )
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                encoded = self.encoder(
                    x=inputs,
                    dynamic_world=dynamic_world,
                    latlons=centers,
                    mask=mask,
                    month=0,
                    eval_task=True,
                )
        else:
            encoded = self.encoder(
                x=inputs,
                dynamic_world=dynamic_world,
                latlons=centers,
                mask=mask,
                month=0,
                eval_task=True,
            )
        return self.head(encoded)
