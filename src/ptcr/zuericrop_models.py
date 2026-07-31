"""Compact causal segmentation backbones for the ZueriCrop screen."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn


def _group_count(channels: int) -> int:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = _group_count(out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs) + self.skip(inputs)


class ConvGRUCell(nn.Module):
    """A conventional causal convolutional GRU cell."""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_dim = hidden_dim
        self.gates = nn.Conv2d(
            input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=padding
        )
        self.candidate = nn.Conv2d(
            input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding
        )

    def forward(self, inputs: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        if state is None:
            state = inputs.new_zeros(
                (inputs.shape[0], self.hidden_dim, inputs.shape[-2], inputs.shape[-1])
            )
        reset, update = torch.sigmoid(self.gates(torch.cat([inputs, state], dim=1))).chunk(2, 1)
        candidate = torch.tanh(self.candidate(torch.cat([inputs, reset * state], dim=1)))
        return (1.0 - update) * state + update * candidate


class HierarchyHeads(nn.Module):
    def __init__(self, hidden_dim: int, class_counts: Mapping[str, int]) -> None:
        super().__init__()
        self.coarse = nn.Conv2d(hidden_dim, int(class_counts["coarse"]), 1)
        self.middle = nn.Conv2d(hidden_dim, int(class_counts["middle"]), 1)
        self.fine = nn.Conv2d(hidden_dim, int(class_counts["fine"]), 1)

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "coarse": self.coarse(hidden),
            "middle": self.middle(hidden),
            "fine": self.fine(hidden),
        }


class TemporalPool2DSegmenter(nn.Module):
    """Fast full-season lower bound: temporal mean followed by a 2-D CNN."""

    architecture = "temporal_pool_2d"

    def __init__(
        self, input_dim: int, class_counts: Mapping[str, int], hidden_dim: int = 48
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(input_dim, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )
        self.heads = HierarchyHeads(hidden_dim, class_counts)

    def forward(
        self, inputs: torch.Tensor, *, return_prefixes: bool = False
    ) -> dict[str, torch.Tensor]:
        if inputs.ndim != 5:
            raise ValueError("ZueriCrop model input must be [B,T,C,H,W]")
        if return_prefixes:
            cumulative = inputs.cumsum(dim=1)
            denominator = torch.arange(
                1, inputs.shape[1] + 1, device=inputs.device, dtype=inputs.dtype
            ).view(1, -1, 1, 1, 1)
            pooled = cumulative / denominator
            flat = pooled.flatten(0, 1)
            outputs = self.heads(self.encoder(flat))
            return {
                tier: value.unflatten(0, (inputs.shape[0], inputs.shape[1]))
                for tier, value in outputs.items()
            }
        return self.heads(self.encoder(inputs.mean(dim=1)))


class CausalConvGRUSegmenter(nn.Module):
    """Single-stage spatial recurrent strong baseline."""

    architecture = "causal_convgru"

    def __init__(
        self, input_dim: int, class_counts: Mapping[str, int], hidden_dim: int = 40
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.cell = ConvGRUCell(hidden_dim, hidden_dim)
        self.refine = ConvBlock(hidden_dim, hidden_dim)
        self.heads = HierarchyHeads(hidden_dim, class_counts)

    def forward(
        self, inputs: torch.Tensor, *, return_prefixes: bool = False
    ) -> dict[str, torch.Tensor]:
        if inputs.ndim != 5:
            raise ValueError("ZueriCrop model input must be [B,T,C,H,W]")
        state = None
        prefix: dict[str, list[torch.Tensor]] = {tier: [] for tier in ("coarse", "middle", "fine")}
        for time in range(inputs.shape[1]):
            state = self.cell(self.stem(inputs[:, time]), state)
            if return_prefixes:
                for tier, logits in self.heads(self.refine(state)).items():
                    prefix[tier].append(logits)
        if return_prefixes:
            return {tier: torch.stack(values, dim=1) for tier, values in prefix.items()}
        assert state is not None
        return self.heads(self.refine(state))


class HierarchicalMultiStageConvGRU(nn.Module):
    """Three causal recurrent stages, one for each frozen hierarchy level.

    Coarse probabilities condition the middle stage and both parent levels
    condition the fine stage.  Parent log-probabilities are also projected to
    the fine logits, which makes the final posterior explicitly tree-aware.
    """

    architecture = "hierarchical_multistage_convgru"

    def __init__(
        self,
        input_dim: int,
        class_counts: Mapping[str, int],
        fine_to_middle: torch.Tensor,
        fine_to_coarse: torch.Tensor,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.class_counts = {key: int(value) for key, value in class_counts.items()}
        if fine_to_middle.shape != (self.class_counts["fine"],):
            raise ValueError("fine_to_middle has the wrong shape")
        if fine_to_coarse.shape != (self.class_counts["fine"],):
            raise ValueError("fine_to_coarse has the wrong shape")
        self.register_buffer("fine_to_middle", fine_to_middle.to(torch.long))
        self.register_buffer("fine_to_coarse", fine_to_coarse.to(torch.long))
        self.stem = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.coarse_cell = ConvGRUCell(hidden_dim, hidden_dim)
        self.coarse_head = nn.Conv2d(hidden_dim, self.class_counts["coarse"], 1)
        self.middle_cell = ConvGRUCell(
            hidden_dim + self.class_counts["coarse"], hidden_dim
        )
        self.middle_head = nn.Conv2d(hidden_dim, self.class_counts["middle"], 1)
        self.fine_cell = ConvGRUCell(
            hidden_dim + self.class_counts["coarse"] + self.class_counts["middle"],
            hidden_dim,
        )
        self.fine_refine = ConvBlock(hidden_dim, hidden_dim)
        self.fine_head = nn.Conv2d(hidden_dim, self.class_counts["fine"], 1)
        self.parent_scale_raw = nn.Parameter(torch.full((2,), 0.54132485))

    def _step(
        self,
        inputs: torch.Tensor,
        states: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        coarse_state, middle_state, fine_state = states
        features = self.stem(inputs)
        coarse_state = self.coarse_cell(features, coarse_state)
        coarse_logits = self.coarse_head(coarse_state)
        coarse_probability = coarse_logits.softmax(dim=1)
        middle_state = self.middle_cell(
            torch.cat([features, coarse_probability], dim=1), middle_state
        )
        middle_logits = self.middle_head(middle_state)
        middle_probability = middle_logits.softmax(dim=1)
        fine_state = self.fine_cell(
            torch.cat([features, coarse_probability, middle_probability], dim=1), fine_state
        )
        fine_logits = self.fine_head(self.fine_refine(fine_state))
        parent_scale = F.softplus(self.parent_scale_raw)
        fine_logits = (
            fine_logits
            + parent_scale[0]
            * F.log_softmax(middle_logits, dim=1)[:, self.fine_to_middle]
            + parent_scale[1]
            * F.log_softmax(coarse_logits, dim=1)[:, self.fine_to_coarse]
        )
        return (
            {"coarse": coarse_logits, "middle": middle_logits, "fine": fine_logits},
            (coarse_state, middle_state, fine_state),
        )

    def forward(
        self, inputs: torch.Tensor, *, return_prefixes: bool = False
    ) -> dict[str, torch.Tensor]:
        if inputs.ndim != 5:
            raise ValueError("ZueriCrop model input must be [B,T,C,H,W]")
        states: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (
            None,
            None,
            None,
        )
        prefix: dict[str, list[torch.Tensor]] = {tier: [] for tier in ("coarse", "middle", "fine")}
        output: dict[str, torch.Tensor] | None = None
        for time in range(inputs.shape[1]):
            output, states = self._step(inputs[:, time], states)
            if return_prefixes:
                for tier, logits in output.items():
                    prefix[tier].append(logits)
        if output is None:
            raise ValueError("input sequence must contain at least one timestep")
        if return_prefixes:
            return {tier: torch.stack(values, dim=1) for tier, values in prefix.items()}
        return output


def build_zuericrop_model(
    architecture: str,
    input_dim: int,
    class_counts: Mapping[str, int],
    *,
    fine_to_middle: torch.Tensor,
    fine_to_coarse: torch.Tensor,
    hidden_dim: int,
) -> nn.Module:
    if architecture == "temporal_pool_2d":
        return TemporalPool2DSegmenter(input_dim, class_counts, hidden_dim)
    if architecture == "causal_convgru":
        return CausalConvGRUSegmenter(input_dim, class_counts, hidden_dim)
    if architecture == "hierarchical_multistage_convgru":
        return HierarchicalMultiStageConvGRU(
            input_dim,
            class_counts,
            fine_to_middle,
            fine_to_coarse,
            hidden_dim,
        )
    raise ValueError(f"unknown ZueriCrop architecture: {architecture}")
