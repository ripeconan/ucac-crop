"""Positive-method backbones for progressive hierarchical crop recognition.

These models test three distinct hypotheses rather than variants of one loss:

* a static-context token can expose whether extra information alone is enough;
* delta-aware recurrent state can handle irregular observations causally;
* phase-routed local tree evidence can separate stable prior information from
  phenological evidence that arrives over the season;
* an evidence-limited prior can retain useful crop-rotation context early while
  guaranteeing that it cannot dominate contradictory in-season evidence.

Every model has the same four-argument forward API so paired source-only
experiments differ only in their frozen configuration.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.models import FourierDateEmbedding, PrestoCropClassifier


class StaticContextEncoder(nn.Module):
    """Encode deployable parcel context without treating category IDs as scalars."""

    def __init__(
        self,
        output_dim: int,
        num_classes: int,
        continuous_mean: tuple[float, float],
        continuous_std: tuple[float, float],
        *,
        use_context: bool,
    ) -> None:
        super().__init__()
        self.use_context = use_context
        self.previous_class = nn.Embedding(num_classes + 1, 24)
        self.irrigation = nn.Embedding(32, 8)
        self.region = nn.Embedding(3, 4)
        self.register_buffer("continuous_mean", torch.tensor(continuous_mean, dtype=torch.float32))
        self.register_buffer(
            "continuous_std",
            torch.tensor(continuous_std, dtype=torch.float32).clamp_min(1e-6),
        )
        self.projection = nn.Sequential(
            nn.Linear(24 + 8 + 4 + 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        self.null_context = nn.Parameter(torch.zeros(1, output_dim))
        nn.init.trunc_normal_(self.null_context, std=0.02)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if not self.use_context:
            return self.null_context.expand(len(context), -1)
        previous = context[:, 0].long().clamp(0, self.previous_class.num_embeddings - 1)
        irrigation = context[:, 1].long().clamp(0, self.irrigation.num_embeddings - 1)
        region = context[:, 4].long().clamp(0, self.region.num_embeddings - 1)
        continuous = (context[:, 2:4].float() - self.continuous_mean) / self.continuous_std
        features = torch.cat(
            [
                self.previous_class(previous),
                self.irrigation(irrigation),
                self.region(region),
                continuous,
            ],
            dim=-1,
        )
        return self.projection(features)


class ContextTokenTransformer(nn.Module):
    """Compute-matched Transformer control with a real or learned-null context token."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, d_model)
        self.date_embedding = FourierDateEmbedding(d_model)
        self.context_encoder = StaticContextEncoder(
            d_model,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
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
        context: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.input_projection(self.input_norm(data))
        tokens = tokens + self.date_embedding(dates.masked_fill(~valid, 0))
        cls = self.cls_token.expand(len(data), -1, -1)
        context_token = self.context_encoder(context)[:, None]
        tokens = torch.cat([cls, context_token, tokens], dim=1)
        prefix = torch.zeros((len(data), 2), dtype=torch.bool, device=data.device)
        padding = torch.cat([prefix, ~valid], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        return self.head(encoded[:, 0])


def _spectral_indices(data: torch.Tensor) -> torch.Tensor:
    values = data[..., :10].float()

    def ratio(left: int, right: int) -> torch.Tensor:
        numerator = values[..., left] - values[..., right]
        denominator = (values[..., left] + values[..., right]).abs().clamp_min(1.0)
        return (numerator / denominator).clamp(-2.0, 2.0)

    # NDVI, red-edge NDVI, green NDWI, and a SWIR vegetation contrast.
    return torch.stack([ratio(6, 2), ratio(7, 3), ratio(1, 6), ratio(6, 8)], dim=-1)


def _observation_quality(data: torch.Tensor) -> torch.Tensor:
    if data.shape[-1] == 10:
        return torch.ones(data.shape[:2], device=data.device, dtype=torch.float32)
    cloud_probability = data[..., 10].float() / 100.0
    return (1.0 - cloud_probability).clamp(0.05, 1.0)


def _time_gaps(dates: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    clean = dates.masked_fill(~valid, 0).float()
    previous = torch.cat([clean[:, :1], clean[:, :-1]], dim=1)
    gaps = (clean - previous).clamp(0, 120) / 30.0
    return gaps.masked_fill(~valid, 0.0)


class ObservationEncoder(nn.Module):
    """Spectral, vegetation-index, quality, gap, and signed-date encoder."""

    def __init__(self, input_channels: int, hidden: int, dropout: float) -> None:
        super().__init__()
        if input_channels not in {10, 11}:
            raise ValueError("CatCrops observation encoder expects 10 or 11 channels")
        self.input_channels = input_channels
        self.spectral_norm = nn.LayerNorm(10)
        self.projection = nn.Linear(10 + 4 + 2, hidden)
        self.date_embedding = FourierDateEmbedding(hidden)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))

    def forward(
        self, data: torch.Tensor, dates: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        quality = _observation_quality(data)
        features = torch.cat(
            [
                self.spectral_norm(data[..., :10].float()),
                _spectral_indices(data),
                _time_gaps(dates, valid)[..., None],
                quality[..., None],
            ],
            dim=-1,
        )
        tokens = self.projection(features)
        tokens = tokens + self.date_embedding(dates.masked_fill(~valid, 0))
        tokens = self.output(tokens).masked_fill(~valid[..., None], 0.0)
        return tokens, quality


class TreeFactorizedHead(nn.Module):
    """Convert local branch evidence into globally normalized leaf energies."""

    def __init__(
        self,
        hidden: int,
        layout: TreeBranchLayout,
        *,
        use_tree: bool,
    ) -> None:
        super().__init__()
        self.n_classes = layout.n_classes
        self.n_parents = len(layout.parents)
        self.max_children = int(layout.child_indices.shape[1])
        path = torch.zeros((self.n_classes, self.n_parents, self.max_children), dtype=torch.float32)
        active = layout.active.cpu()
        slots = layout.true_child_slot.cpu()
        for class_index in range(self.n_classes):
            for parent_index in range(self.n_parents):
                if bool(active[class_index, parent_index]):
                    path[class_index, parent_index, int(slots[class_index, parent_index])] = 1.0
        depth = path.sum(dim=(1, 2)).clamp_min(1).sqrt()
        self.register_buffer("path", path, persistent=True)
        self.register_buffer("path_scale", depth, persistent=True)
        self.use_tree = use_tree
        self.branch = nn.Linear(hidden, self.n_parents * self.max_children)
        self.leaf = nn.Linear(hidden, self.n_classes)
        self.context_branch = nn.Linear(hidden, self.n_parents * self.max_children)
        self.context_leaf = nn.Linear(hidden, self.n_classes)
        self.tree_logit = nn.Parameter(torch.zeros(()))
        self.context_logit = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        states: torch.Tensor,
        state_weight: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if states.ndim == 2:
            states = states[:, None]
            state_weight = state_weight[:, None]
        normalizer = state_weight.sum(dim=1, keepdim=True).clamp_min(1.0).sqrt()
        weighted = states * state_weight[..., None]
        leaf = self.leaf(weighted).sum(dim=1) / normalizer
        leaf = leaf + torch.sigmoid(self.context_logit) * self.context_leaf(context)
        if not self.use_tree:
            return leaf
        branch = self.branch(weighted).reshape(
            len(states), states.shape[1], self.n_parents, self.max_children
        )
        branch = branch.sum(dim=1) / normalizer[..., None]
        context_branch = self.context_branch(context).reshape(
            len(states), self.n_parents, self.max_children
        )
        branch = branch + torch.sigmoid(self.context_logit) * context_branch
        tree_leaf = torch.einsum("bpk,cpk->bc", branch, self.path) / self.path_scale
        return leaf + torch.sigmoid(self.tree_logit) * tree_leaf


class DeltaTreeGRU(nn.Module):
    """Causal delta-aware recurrent backbone with local tree evidence."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        layout: TreeBranchLayout,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        hidden: int = 128,
        layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.observations = ObservationEncoder(input_channels, hidden, dropout)
        self.context_encoder = StaticContextEncoder(
            hidden,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.initial_state = nn.Linear(hidden, hidden * layers)
        self.layers = layers
        self.gru = nn.GRU(
            hidden,
            hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = TreeFactorizedHead(hidden, layout, use_tree=True)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        tokens, quality = self.observations(data, dates, valid)
        context_state = self.context_encoder(context)
        initial = self.initial_state(context_state).reshape(len(data), self.layers, -1)
        initial = initial.transpose(0, 1).contiguous()
        encoded, _ = self.gru(tokens, initial)
        last = (valid.sum(dim=1) - 1).clamp(min=0, max=data.shape[1] - 1)
        state = encoded[torch.arange(len(data), device=data.device), last]
        has_observation = valid.any(dim=1)
        state = torch.where(has_observation[:, None], state, context_state)
        weight = quality.gather(1, last[:, None]).squeeze(1)
        weight = torch.where(has_observation, weight, torch.ones_like(weight))
        return self.head(state, weight, context_state)


class PhaseTreeEvidence(nn.Module):
    """Route observations to ordered phenology states and accumulate tree evidence."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        layout: TreeBranchLayout,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        use_tree: bool,
        seasons: int,
        hidden: int = 128,
        heads: int = 8,
        layers: int = 2,
        feedforward: int = 384,
        dropout: float = 0.1,
        phases_per_season: int = 6,
    ) -> None:
        super().__init__()
        if seasons not in {1, 2}:
            raise ValueError("phase evidence supports one or two seasons")
        base = torch.linspace(15.0, 350.0, phases_per_season)
        centers = base if seasons == 1 else torch.cat([base - 365.25, base])
        self.register_buffer("phase_centers", centers, persistent=True)
        self.log_width = nn.Parameter(torch.full((len(centers),), math.log(55.0)))
        self.phase_embedding = nn.Parameter(torch.zeros(1, len(centers), hidden))
        self.observations = ObservationEncoder(input_channels, hidden, dropout)
        self.content_gate = nn.Linear(hidden, len(centers))
        self.context_encoder = StaticContextEncoder(
            hidden,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.context_condition = nn.Linear(hidden, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.phase_mixer = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(hidden),
            enable_nested_tensor=False,
        )
        self.head = TreeFactorizedHead(hidden, layout, use_tree=use_tree)
        nn.init.trunc_normal_(self.phase_embedding, std=0.02)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        tokens, quality = self.observations(data, dates, valid)
        widths = self.log_width.exp().clamp(20.0, 120.0)
        distance = dates.float()[..., None] - self.phase_centers
        calendar = -0.5 * (distance / widths).square()
        content = nn.functional.logsigmoid(self.content_gate(tokens))
        log_weight = (calendar + content).clamp(min=-20.0, max=0.0)
        weight = log_weight.exp()
        weight = weight * valid[..., None] * quality[..., None]
        denominator = weight.sum(dim=1).clamp_min(1e-6)
        pooled = torch.einsum("btp,bth->bph", weight, tokens) / denominator[..., None]
        coverage = denominator / (denominator + 2.0)
        context_state = self.context_encoder(context)
        phases = pooled + self.phase_embedding + self.context_condition(context_state)[:, None]
        unavailable = coverage < 0.02
        # Month-one prefixes can leave late phases empty, but every parcel has
        # at least one observed phase.  The mask prevents learned future-phase
        # constants from acting like sample-specific evidence.
        mixed = self.phase_mixer(phases, src_key_padding_mask=unavailable)
        mixed = mixed.masked_fill(unavailable[..., None], 0.0)
        return self.head(mixed, coverage.masked_fill(unavailable, 0.0), context_state)


class EvidenceLimitedPriorFusion(nn.Module):
    """Fuse a bounded static prior with context-free seasonal evidence.

    The previous crop is extremely predictive for the majority of parcels, but
    an unconstrained context token can lock the model onto that crop when a true
    rotation occurs.  This module makes the two sources identifiable:

    * the dynamic path never sees parcel context;
    * the static path has a strict, learned logit budget;
    * disagreement can only *reduce* the prior as reliable seasonal evidence
      accumulates.

    Thus the prior is useful when observations are scarce, yet it cannot erase
    arbitrarily strong contradictory evidence later in the season.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        layout: TreeBranchLayout,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        seasons: int,
        hidden: int = 128,
        heads: int = 8,
        layers: int = 2,
        feedforward: int = 384,
        dropout: float = 0.1,
        phases_per_season: int = 6,
        max_prior_budget: float = 2.0,
    ) -> None:
        super().__init__()
        if seasons not in {1, 2}:
            raise ValueError("evidence-limited fusion supports one or two seasons")
        base = torch.linspace(15.0, 350.0, phases_per_season)
        centers = base if seasons == 1 else torch.cat([base - 365.25, base])
        self.register_buffer("phase_centers", centers, persistent=True)
        self.log_width = nn.Parameter(torch.full((len(centers),), math.log(55.0)))
        self.phase_embedding = nn.Parameter(torch.zeros(1, len(centers), hidden))
        self.observations = ObservationEncoder(input_channels, hidden, dropout)
        self.content_gate = nn.Linear(hidden, len(centers))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.phase_mixer = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(hidden),
            enable_nested_tensor=False,
        )
        self.dynamic_head = TreeFactorizedHead(hidden, layout, use_tree=True)

        # Context is deliberately absent from the phase encoder.  Its only path
        # to the prediction is this separately bounded prior distribution.
        self.context_encoder = StaticContextEncoder(
            hidden,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.prior_head = nn.Linear(hidden, num_classes)
        self.prior_budget_logit = nn.Parameter(torch.zeros(()))
        self.max_prior_budget = float(max_prior_budget)
        self.override_gate = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.num_classes = num_classes
        nn.init.trunc_normal_(self.phase_embedding, std=0.02)

    @staticmethod
    def _normalized_js(
        dynamic_posterior: torch.Tensor, prior_posterior: torch.Tensor
    ) -> torch.Tensor:
        mixture = 0.5 * (dynamic_posterior + prior_posterior)
        dynamic_kl = (
            dynamic_posterior
            * (dynamic_posterior.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())
        ).sum(dim=-1)
        prior_kl = (
            prior_posterior
            * (prior_posterior.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())
        ).sum(dim=-1)
        return (0.5 * (dynamic_kl + prior_kl) / math.log(2.0)).clamp(0.0, 1.0)

    def _fusion_components(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        tokens, quality = self.observations(data, dates, valid)
        widths = self.log_width.exp().clamp(20.0, 120.0)
        distance = dates.float()[..., None] - self.phase_centers
        calendar = -0.5 * (distance / widths).square()
        content = nn.functional.logsigmoid(self.content_gate(tokens))
        weight = (calendar + content).clamp(min=-20.0, max=0.0).exp()
        weight = weight * valid[..., None] * quality[..., None]
        denominator = weight.sum(dim=1).clamp_min(1e-6)
        pooled = torch.einsum("btp,bth->bph", weight, tokens) / denominator[..., None]
        coverage = denominator / (denominator + 2.0)
        unavailable = coverage < 0.02
        mixed = self.phase_mixer(pooled + self.phase_embedding, src_key_padding_mask=unavailable)
        mixed = mixed.masked_fill(unavailable[..., None], 0.0)

        # Passing zeros prevents sample-specific context from leaking into the
        # dynamic tree head; its linear bias remains a legitimate class prior.
        dynamic_context = torch.zeros_like(mixed[:, 0])
        dynamic_logits = self.dynamic_head(
            mixed, coverage.masked_fill(unavailable, 0.0), dynamic_context
        )

        context_state = self.context_encoder(context)
        raw_prior = self.prior_head(context_state)
        raw_prior = raw_prior - raw_prior.mean(dim=-1, keepdim=True)
        # Shape is bounded per class before the global prior budget is applied.
        prior_shape = torch.tanh(raw_prior)
        prior_posterior = torch.softmax(prior_shape, dim=-1)
        dynamic_posterior = torch.softmax(dynamic_logits, dim=-1)
        conflict = self._normalized_js(dynamic_posterior, prior_posterior)

        valid_dates = dates.masked_fill(~valid, -32768).float()
        latest_current_day = valid_dates.clamp(min=0.0, max=365.25).max(dim=1).values
        season_progress = (latest_current_day / 365.25).clamp(0.0, 1.0)
        current_phases = self.phase_centers >= 0
        current_coverage = coverage[:, current_phases].mean(dim=1).clamp(0.0, 1.0)
        known_previous = context[:, 0].gt(0).float()
        return (
            dynamic_logits,
            prior_shape,
            conflict,
            current_coverage,
            season_progress,
            known_previous,
        )

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        (
            dynamic_logits,
            prior_shape,
            conflict,
            current_coverage,
            season_progress,
            known_previous,
        ) = self._fusion_components(data, dates, valid, context)
        dynamic_posterior = torch.softmax(dynamic_logits, dim=-1)
        entropy = -(dynamic_posterior * dynamic_posterior.clamp_min(1e-8).log()).sum(
            dim=-1
        ) / math.log(self.num_classes)
        dynamic_confidence = (1.0 - entropy).clamp(0.0, 1.0)
        gate_features = torch.stack(
            [current_coverage, season_progress, dynamic_confidence, conflict], dim=-1
        )
        learned_override = torch.sigmoid(self.override_gate(gate_features).squeeze(-1))
        # The product with coverage/progress is a structural monotonic anchor:
        # a weak early observation cannot switch off the prior by itself.
        evidence_reliability = learned_override * torch.sqrt(
            (current_coverage * season_progress).clamp_min(0.0)
        )
        attenuation = 1.0 - evidence_reliability * torch.sqrt(conflict)
        budget = self.max_prior_budget * torch.sigmoid(self.prior_budget_logit)
        prior_weight = budget * attenuation.clamp(0.0, 1.0) * known_previous
        return dynamic_logits + prior_weight[:, None] * prior_shape


class RotationSupervisedPriorFusion(EvidenceLimitedPriorFusion):
    """Predict when the historical prior is invalid and causally gate it.

    Source labels provide a free auxiliary target: whether the known previous
    crop differs from the current crop.  The target is used only during source
    training.  At deployment the gate is predicted from accumulated seasonal
    evidence and its disagreement with the static prior.  This preserves a
    strong prior for stable parcels while giving genuine rotations a learned
    escape path.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        kwargs["max_prior_budget"] = 4.0
        super().__init__(*args, **kwargs)

    def forward_with_auxiliary(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            dynamic_logits,
            prior_shape,
            conflict,
            current_coverage_mean,
            season_progress,
            known_previous,
        ) = self._fusion_components(data, dates, valid, context)
        dynamic_posterior = torch.softmax(dynamic_logits, dim=-1)
        entropy = -(dynamic_posterior * dynamic_posterior.clamp_min(1e-8).log()).sum(
            dim=-1
        ) / math.log(self.num_classes)
        dynamic_confidence = (1.0 - entropy).clamp(0.0, 1.0)
        # Mean phase coverage is conservative for the unsupervised gate.  The
        # supervised gate instead uses a union-style coverage measure so it can
        # approach full override once several current-season phases are seen.
        current_coverage = 1.0 - (1.0 - current_coverage_mean).pow(6.0)
        gate_features = torch.stack(
            [current_coverage, season_progress, dynamic_confidence, conflict], dim=-1
        )
        rotation_logit = self.override_gate(gate_features).squeeze(-1)
        rotation_probability = torch.sigmoid(rotation_logit)
        evidence_available = torch.sqrt((current_coverage * season_progress).clamp(0.0, 1.0))
        budget = self.max_prior_budget * torch.sigmoid(self.prior_budget_logit)
        prior_weight = budget * (1.0 - rotation_probability * evidence_available)
        prior_weight = prior_weight.clamp_min(0.0) * known_previous
        logits = dynamic_logits + prior_weight[:, None] * prior_shape
        return logits, rotation_logit, known_previous

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        logits, _, _ = self.forward_with_auxiliary(data, dates, valid, context)
        return logits


class CrossYearDeltaEvidence(nn.Module):
    """Classify from causally available, day-aligned cross-year change evidence.

    The full previous season is available at deployment.  Each current-season
    observation is softly matched to observations near the same day of year in
    the previous season.  The encoder therefore sees absolute current state and
    explicit signed/absolute cross-year change instead of having to discover
    this relation from a concatenated two-year sequence.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        layout: TreeBranchLayout,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        use_tree: bool,
        hidden: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_channels not in {10, 11}:
            raise ValueError("cross-year delta encoder expects 10 or 11 channels")
        self.current_norm = nn.LayerNorm(10)
        self.reference_norm = nn.LayerNorm(10)
        self.delta_norm = nn.LayerNorm(10)
        self.input_projection = nn.Linear(10 * 3 + 4 * 2 + 3, hidden)
        self.date_embedding = FourierDateEmbedding(hidden)
        self.season_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.log_alignment_width = nn.Parameter(torch.tensor(math.log(35.0)))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(hidden),
            enable_nested_tensor=False,
        )
        self.context_encoder = StaticContextEncoder(
            hidden,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.head = TreeFactorizedHead(hidden, layout, use_tree=use_tree)
        nn.init.trunc_normal_(self.season_token, std=0.02)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        spectral = data[..., :10].float()
        previous_valid = valid & dates.lt(0)
        current_valid = valid & dates.ge(0)
        current_day = dates.float()[..., None]
        previous_day = dates.float()[:, None, :] + 365.25
        width = self.log_alignment_width.exp().clamp(15.0, 90.0)
        alignment = -0.5 * ((current_day - previous_day) / width).square()
        alignment = alignment.masked_fill(~previous_valid[:, None, :], -30.0)
        weight = alignment.exp() * previous_valid[:, None, :]
        denominator = weight.sum(dim=-1).clamp_min(1e-6)
        reference = torch.einsum("bts,bsc->btc", weight, spectral)
        reference = reference / denominator[..., None]
        has_reference = previous_valid.any(dim=1)
        reference = reference * has_reference[:, None, None]
        delta = spectral - reference
        match_coverage = denominator / (denominator + 1.0)
        match_coverage = match_coverage * has_reference[:, None]
        quality = _observation_quality(data)
        features = torch.cat(
            [
                self.current_norm(spectral),
                self.reference_norm(reference),
                self.delta_norm(delta),
                _spectral_indices(data),
                _spectral_indices(
                    torch.cat([reference, data[..., 10:11]], dim=-1)
                    if data.shape[-1] == 11
                    else reference
                ),
                _time_gaps(dates, current_valid)[..., None],
                quality[..., None],
                match_coverage[..., None],
            ],
            dim=-1,
        )
        tokens = self.input_projection(features)
        tokens = tokens + self.date_embedding(dates.masked_fill(~current_valid, 0))
        tokens = tokens.masked_fill(~current_valid[..., None], 0.0)
        season_token = self.season_token.expand(len(data), -1, -1)
        encoded = self.encoder(
            torch.cat([season_token, tokens], dim=1),
            src_key_padding_mask=torch.cat(
                [
                    torch.zeros((len(data), 1), dtype=torch.bool, device=data.device),
                    ~current_valid,
                ],
                dim=1,
            ),
        )
        state = encoded[:, 0]
        context_state = self.context_encoder(context)
        return self.head(state, torch.ones(len(data), device=data.device), context_state)


class CrossYearAugmentedTransformer(nn.Module):
    """Strong two-year Transformer with an additive aligned-change branch.

    Unlike :class:`CrossYearDeltaEvidence`, this model retains every raw token
    from the compute-matched two-year Transformer.  The explicit delta branch
    is zero-initialized, so it must earn a deviation from that strong baseline
    rather than replacing useful absolute phenology.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, d_model)
        self.delta_norm = nn.LayerNorm(10)
        self.absolute_delta_norm = nn.LayerNorm(10)
        self.delta_projection = nn.Linear(10 + 10 + 4 + 1, d_model)
        nn.init.zeros_(self.delta_projection.weight)
        nn.init.zeros_(self.delta_projection.bias)
        self.date_embedding = FourierDateEmbedding(d_model)
        self.year_segment = nn.Embedding(2, d_model)
        self.context_encoder = StaticContextEncoder(
            d_model,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.log_alignment_width = nn.Parameter(torch.tensor(math.log(35.0)))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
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
        context: torch.Tensor,
    ) -> torch.Tensor:
        spectral = data[..., :10].float()
        previous_valid = valid & dates.lt(0)
        current_valid = valid & dates.ge(0)
        current_day = dates.float()[..., None]
        previous_day = dates.float()[:, None, :] + 365.25
        width = self.log_alignment_width.exp().clamp(15.0, 90.0)
        alignment = -0.5 * ((current_day - previous_day) / width).square()
        weight = alignment.clamp(min=-30.0).exp() * previous_valid[:, None, :]
        denominator = weight.sum(dim=-1).clamp_min(1e-6)
        reference = torch.einsum("bts,bsc->btc", weight, spectral)
        reference = reference / denominator[..., None]
        has_reference = previous_valid.any(dim=1)
        reference = reference * has_reference[:, None, None]
        delta = spectral - reference
        reference_indices = _spectral_indices(reference)
        current_indices = _spectral_indices(data)
        match_coverage = denominator / (denominator + 1.0)
        match_coverage = match_coverage * has_reference[:, None]
        delta_features = torch.cat(
            [
                self.delta_norm(delta),
                self.absolute_delta_norm(delta.abs()),
                current_indices - reference_indices,
                match_coverage[..., None],
            ],
            dim=-1,
        )
        tokens = self.input_projection(self.input_norm(data))
        tokens = tokens + self.date_embedding(dates.masked_fill(~valid, 0))
        tokens = tokens + self.year_segment(dates.ge(0).long())
        tokens = tokens + self.delta_projection(delta_features) * current_valid[..., None]
        cls = self.cls_token.expand(len(data), -1, -1)
        context_token = self.context_encoder(context)[:, None]
        encoded = self.encoder(
            torch.cat([cls, context_token, tokens], dim=1),
            src_key_padding_mask=torch.cat(
                [
                    torch.zeros((len(data), 2), dtype=torch.bool, device=data.device),
                    ~valid,
                ],
                dim=1,
            ),
        )
        return self.head(encoded[:, 0])


class ClassConditionalPhenologyEnergyTransformer(nn.Module):
    """Augment a strong Transformer with class-conditional phenology energy.

    A discriminative CLS token can hide which observations support each crop.
    This branch instead learns a date-dependent prototype for every class and
    scores the actually observed current-season spectrum against every one of
    them.  Its contribution is zero-initialized, so the auditable phenology
    energy must improve the matched Transformer rather than replace it.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, d_model)
        self.date_embedding = FourierDateEmbedding(d_model)
        self.year_segment = nn.Embedding(2, d_model)
        self.context_encoder = StaticContextEncoder(
            d_model,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.base_head = nn.Linear(d_model, num_classes)

        prototype_dim = 32
        self.spectral_norm = nn.LayerNorm(10)
        self.observation_projection = nn.Linear(10, prototype_dim)
        self.prototype_date_embedding = FourierDateEmbedding(prototype_dim)
        self.class_prototype = nn.Embedding(num_classes, prototype_dim)
        self.prototype_decoder = nn.Sequential(
            nn.Linear(prototype_dim, prototype_dim * 2),
            nn.GELU(),
            nn.Linear(prototype_dim * 2, prototype_dim),
        )
        self.phenology_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.class_prototype.weight, std=0.02)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.input_projection(self.input_norm(data.float()))
        tokens = tokens + self.date_embedding(dates.masked_fill(~valid, 0))
        tokens = tokens + self.year_segment(dates.ge(0).long())
        tokens = tokens.masked_fill(~valid[..., None], 0.0)
        cls = self.cls_token.expand(len(data), -1, -1)
        context_token = self.context_encoder(context)[:, None]
        encoded = self.encoder(
            torch.cat([cls, context_token, tokens], dim=1),
            src_key_padding_mask=torch.cat(
                [
                    torch.zeros((len(data), 2), dtype=torch.bool, device=data.device),
                    ~valid,
                ],
                dim=1,
            ),
        )
        base_logits = self.base_head(encoded[:, 0])

        current_valid = valid & dates.ge(0)
        observation = self.observation_projection(self.spectral_norm(data[..., :10].float()))
        date_state = self.prototype_date_embedding(dates.masked_fill(~current_valid, 0))
        class_state = self.class_prototype.weight[None, :, None, :]
        prototypes = self.prototype_decoder(date_state[:, None, :, :] + class_state)
        squared_distance = (observation[:, None, :, :] - prototypes).square().mean(dim=-1)
        weight = current_valid[:, None, :].float()
        mean_distance = (squared_distance * weight).sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0)
        energy = -mean_distance
        standardized_energy = (energy - energy.mean(dim=-1, keepdim=True)) / energy.std(
            dim=-1, keepdim=True
        ).clamp_min(1e-4)
        return base_logits + 2.0 * torch.tanh(self.phenology_scale) * standardized_energy


class MultiScaleDynamicsTransformer(nn.Module):
    """Fuse global attention with local, rate-aware phenology dynamics.

    The matched Transformer can attend to every observation, but it has no
    explicit bias for the short local shapes (green-up, peak and senescence)
    that distinguish crops in a partial season.  This backbone adds two
    complementary signals before global attention:

    * gap-normalized first differences of the spectrum and vegetation indices;
    * depthwise temporal filters at three- and seven-observation scales.

    Historical and current seasons are filtered independently so a convolution
    can never create an artificial change across the year boundary.  Invalid
    future observations are zeroed before every local operation, preserving the
    progressive-prefix protocol.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, d_model)
        self.delta_norm = nn.LayerNorm(10 + 4)
        self.delta_projection = nn.Sequential(
            nn.Linear(10 + 4 + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.date_embedding = FourierDateEmbedding(d_model)
        self.year_segment = nn.Embedding(2, d_model)
        self.context_encoder = StaticContextEncoder(
            d_model,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.local_filters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        d_model,
                        d_model,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                        groups=d_model,
                    ),
                    nn.GELU(),
                    nn.Conv1d(d_model, d_model, kernel_size=1),
                )
                for kernel_size in (3, 7)
            ]
        )
        self.local_norm = nn.LayerNorm(d_model)
        self.local_scale = nn.Parameter(torch.full((2,), 0.1))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d_model, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _local_dynamics(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        # Do not allow a temporal kernel to join the end of the historical
        # season to the beginning of the current season.
        previous = valid & ~current
        output = torch.zeros_like(tokens)
        for scale, local_filter in zip(self.local_scale, self.local_filters, strict=True):
            filtered = torch.zeros_like(tokens)
            for season_valid in (previous, valid & current):
                branch_input = tokens.masked_fill(~season_valid[..., None], 0.0)
                branch = local_filter(branch_input.transpose(1, 2)).transpose(1, 2)
                filtered = filtered + branch.masked_fill(~season_valid[..., None], 0.0)
            output = output + torch.tanh(scale) * filtered
        return self.local_norm(output).masked_fill(~valid[..., None], 0.0)

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        safe_data = data.float().masked_fill(~valid[..., None], 0.0)
        current = dates.ge(0)
        tokens = self.input_projection(self.input_norm(safe_data))
        tokens = tokens + self.date_embedding(dates.masked_fill(~valid, 0))
        tokens = tokens + self.year_segment(current.long())
        tokens = tokens.masked_fill(~valid[..., None], 0.0)

        previous_data = torch.cat([safe_data[:, :1], safe_data[:, :-1]], dim=1)
        previous_indices = torch.cat(
            [_spectral_indices(safe_data)[:, :1], _spectral_indices(safe_data)[:, :-1]],
            dim=1,
        )
        previous_valid = torch.cat([valid[:, :1], valid[:, :-1]], dim=1)
        previous_current = torch.cat([current[:, :1], current[:, :-1]], dim=1)
        comparable = valid & previous_valid & current.eq(previous_current)
        gap_days = _time_gaps(dates, valid).mul(30.0).clamp_min(1.0)
        rate_scale = gap_days.sqrt().reciprocal()
        spectral_rate = (safe_data[..., :10] - previous_data[..., :10]) * rate_scale[..., None]
        index_rate = (_spectral_indices(safe_data) - previous_indices) * rate_scale[..., None]
        rate = torch.cat([spectral_rate, index_rate], dim=-1)
        rate = self.delta_norm(rate).masked_fill(~comparable[..., None], 0.0)
        dynamic_features = torch.cat(
            [rate, gap_days.log1p()[..., None] / math.log(121.0), comparable[..., None]],
            dim=-1,
        )
        tokens = tokens + self.delta_projection(dynamic_features)
        tokens = tokens + self._local_dynamics(tokens, valid, current)
        tokens = tokens.masked_fill(~valid[..., None], 0.0)

        cls = self.cls_token.expand(len(data), -1, -1)
        context_token = self.context_encoder(context)[:, None]
        encoded = self.encoder(
            torch.cat([cls, context_token, tokens], dim=1),
            src_key_padding_mask=torch.cat(
                [
                    torch.zeros((len(data), 2), dtype=torch.bool, device=data.device),
                    ~valid,
                ],
                dim=1,
            ),
        )
        return self.head(encoded[:, 0])


def _catcrops_to_presto_monthly(
    data: torch.Tensor,
    dates: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert an observed CatCrops prefix to Presto's monthly input layout."""

    if data.shape[-1] not in {10, 11}:
        raise ValueError("CatCrops-to-Presto conversion expects 10 or 11 channels")
    batch = len(data)
    inputs = torch.zeros((batch, 12, 17), dtype=torch.float32, device=data.device)
    mask = torch.ones((batch, 12, 17), dtype=torch.bool, device=data.device)
    month_ends = torch.tensor(
        [30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333],
        device=dates.device,
    )
    month = torch.bucketize(dates.contiguous(), month_ends, right=False).clamp(0, 11)
    current_valid = valid & dates.ge(0)
    # Prefer the least cloudy observation when CP is available; the public
    # Presto adapter otherwise uses low red reflectance as a deterministic
    # cloud heuristic.
    quality_score = data[..., 10].float() if data.shape[-1] == 11 else data[..., 2].float()
    for month_index in range(12):
        candidates = current_valid & month.eq(month_index)
        selected = quality_score.masked_fill(~candidates, torch.inf).argmin(dim=1)
        has_observation = candidates.any(dim=1)
        row = torch.arange(batch, device=data.device)
        spectral = data[row, selected, :10].float().div(10_000.0).clamp(0.0, 1.5)
        inputs[:, month_index, 2:12] = spectral * has_observation[:, None]
        mask[:, month_index, 2:12] = ~has_observation[:, None]
        red = spectral[:, 2]
        nir = spectral[:, 6]
        ndvi = (nir - red) / (nir + red).abs().clamp_min(1e-6)
        inputs[:, month_index, 16] = ndvi * has_observation
        mask[:, month_index, 16] = ~has_observation
    return inputs, mask


class PretrainedEOFusionTransformer(nn.Module):
    """Fuse the strong local Transformer with a frozen pretrained EO encoder.

    Presto contributes external self-supervised representation knowledge, while
    the matched irregular-observation Transformer retains the full-resolution
    CatCrops signal and static parcel context.  A small learned residual scale
    makes this an additive evidence test instead of replacing the strong model.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        eurocrops_ssl_source: Path,
        eurocropsml_source: Path,
        pretrained_weights: Path,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.base = ContextTokenTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
        self.presto = PrestoCropClassifier(
            num_classes,
            eurocrops_ssl_source,
            eurocropsml_source,
            pretrained_weights,
            freeze_encoder=True,
        )
        self.presto_norm = nn.LayerNorm(num_classes)
        self.presto_scale = nn.Parameter(torch.tensor(0.05))

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        base_logits = self.base(data, dates, valid, context)
        monthly, monthly_mask = _catcrops_to_presto_monthly(data, dates, valid)
        # Region-level centers are deployable constants, used only for Presto's
        # positional input.  They do not inspect parcel or target labels.
        baixter = torch.tensor([42.03, 3.08], device=data.device)
        lleida = torch.tensor([41.62, 0.62], device=data.device)
        centers = torch.where(context[:, 4:5].round().eq(2), lleida, baixter)
        presto_logits = self.presto(monthly, monthly_mask, centers)
        residual = self.presto_norm(presto_logits.float()).to(base_logits.dtype)
        return base_logits + 2.0 * torch.tanh(self.presto_scale) * residual


class FactorizedPriorRevisionTransformer(nn.Module):
    """Factor crop prediction into prior validity and replacement identity.

    For a parcel with known previous crop ``p``, the posterior is

    ``P(y=p)=1-r`` and ``P(y=k!=p)=r*q(k | k!=p)``.

    Here ``r`` is a causal, prefix-specific probability that the previous-crop
    prior is invalid, while ``q`` is a temporal evidence expert.  Ordinary crop
    cross-entropy therefore supervises both the rotation decision and the new
    crop identity without an independently tuned routing threshold.  The
    temporal expert receives environmental context with the previous-crop
    field masked, preventing it from taking the same shortcut as the prior.
    """

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        context_mean: tuple[float, float],
        context_std: tuple[float, float],
        *,
        use_context: bool,
        use_transition_prior: bool = False,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_transition_prior = use_transition_prior
        self.input_norm = nn.LayerNorm(input_channels)
        self.input_projection = nn.Linear(input_channels, d_model)
        self.date_embedding = FourierDateEmbedding(d_model)
        self.year_segment = nn.Embedding(2, d_model)
        self.environment_encoder = StaticContextEncoder(
            d_model,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.evidence_head = nn.Linear(d_model, num_classes)
        self.previous_query = nn.Embedding(num_classes + 1, 32)
        self.transition_prior = nn.Embedding(num_classes + 1, num_classes)
        self.transition_budget_logit = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.transition_prior.weight)
        self.revision_gate = nn.Sequential(
            nn.Linear(d_model + 32 + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # Source prevalence is close to 20%; starting there avoids an unstable
        # 50/50 prior before any current-season evidence has arrived.
        nn.init.constant_(self.revision_gate[-1].bias, math.log(0.2 / 0.8))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward_with_auxiliary(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.input_projection(self.input_norm(data.float()))
        tokens = tokens + self.date_embedding(dates.masked_fill(~valid, 0))
        tokens = tokens + self.year_segment(dates.ge(0).long())
        tokens = tokens.masked_fill(~valid[..., None], 0.0)

        # Environmental features remain available, but the temporal expert is
        # not allowed to copy the previous-crop category through this token.
        environment_context = context.clone()
        environment_context[:, 0] = 0
        environment_token = self.environment_encoder(environment_context)[:, None]
        cls = self.cls_token.expand(len(data), -1, -1)
        encoded = self.encoder(
            torch.cat([cls, environment_token, tokens], dim=1),
            src_key_padding_mask=torch.cat(
                [
                    torch.zeros((len(data), 2), dtype=torch.bool, device=data.device),
                    ~valid,
                ],
                dim=1,
            ),
        )
        state = encoded[:, 0]
        evidence_logits = self.evidence_head(state)
        evidence_probability = evidence_logits.softmax(dim=-1)

        previous = context[:, 0].long().clamp(0, self.num_classes)
        known_previous = previous.gt(0)
        previous_index = (previous - 1).clamp_min(0)
        previous_probability = evidence_probability.gather(1, previous_index[:, None]).squeeze(1)
        replacement_logits = evidence_logits
        if self.use_transition_prior:
            # The old crop may inform which *different* crop is plausible, but
            # this bounded term cannot put mass back on the old crop below.
            transition_budget = 2.0 * torch.sigmoid(self.transition_budget_logit)
            replacement_logits = replacement_logits + transition_budget * self.transition_prior(
                previous
            )
        alternative_logits = replacement_logits.scatter(1, previous_index[:, None], -torch.inf)
        alternative_probability = alternative_logits.softmax(dim=-1)
        alternative_confidence = alternative_probability.max(dim=-1).values
        current_coverage = (valid & dates.ge(0)).float().mean(dim=1)
        gate_features = torch.cat(
            [
                state,
                self.previous_query(previous),
                previous_probability[:, None],
                alternative_confidence[:, None],
                current_coverage[:, None],
            ],
            dim=-1,
        )
        revision_logit = self.revision_gate(gate_features).squeeze(-1)
        revision_probability = torch.sigmoid(revision_logit)

        posterior = alternative_probability * revision_probability[:, None]
        posterior = posterior.scatter_add(
            1,
            previous_index[:, None],
            (1.0 - revision_probability)[:, None],
        )
        posterior = torch.where(known_previous[:, None], posterior, evidence_probability)
        return posterior.clamp_min(1e-8).log(), revision_logit, known_previous.float()

    def forward(
        self,
        data: torch.Tensor,
        dates: torch.Tensor,
        valid: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        logits, _, _ = self.forward_with_auxiliary(data, dates, valid, context)
        return logits


def build_positive_backbone(
    model_name: str,
    input_channels: int,
    num_classes: int,
    layout: TreeBranchLayout,
    context_mean: tuple[float, float],
    context_std: tuple[float, float],
    *,
    use_context: bool,
    history: str,
    d_model: int,
    layers: int,
    heads: int,
    feedforward: int,
    dropout: float,
    eurocrops_ssl_source: Path | None = None,
    eurocropsml_source: Path | None = None,
    pretrained_weights: Path | None = None,
) -> nn.Module:
    if model_name in {"context_transformer", "counterfactual_prior_transformer"}:
        return ContextTokenTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "delta_tree_gru":
        return DeltaTreeGRU(
            input_channels,
            num_classes,
            layout,
            context_mean,
            context_std,
            use_context=use_context,
            hidden=d_model,
            layers=layers,
            dropout=dropout,
        )
    if model_name in {"phase_leaf", "phase_tree"}:
        return PhaseTreeEvidence(
            input_channels,
            num_classes,
            layout,
            context_mean,
            context_std,
            use_context=use_context,
            use_tree=model_name == "phase_tree",
            seasons=2 if history == "two_year" else 1,
            hidden=d_model,
            heads=heads,
            layers=max(1, min(layers, 2)),
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "conflict_phase_tree":
        return EvidenceLimitedPriorFusion(
            input_channels,
            num_classes,
            layout,
            context_mean,
            context_std,
            use_context=use_context,
            seasons=2 if history == "two_year" else 1,
            hidden=d_model,
            heads=heads,
            layers=max(1, min(layers, 2)),
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "rotation_gate_tree":
        return RotationSupervisedPriorFusion(
            input_channels,
            num_classes,
            layout,
            context_mean,
            context_std,
            use_context=use_context,
            seasons=2 if history == "two_year" else 1,
            hidden=d_model,
            heads=heads,
            layers=max(1, min(layers, 2)),
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name in {"year_delta_leaf", "year_delta_tree"}:
        if history != "two_year":
            raise ValueError("cross-year delta models require two_year history")
        return CrossYearDeltaEvidence(
            input_channels,
            num_classes,
            layout,
            context_mean,
            context_std,
            use_context=use_context,
            use_tree=model_name == "year_delta_tree",
            hidden=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "year_delta_transformer":
        if history != "two_year":
            raise ValueError("cross-year augmented Transformer requires two_year history")
        return CrossYearAugmentedTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "prior_revision_transformer":
        return FactorizedPriorRevisionTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "phenology_energy_transformer":
        return ClassConditionalPhenologyEnergyTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "multiscale_dynamics_transformer":
        return MultiScaleDynamicsTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "pretrained_eo_fusion_transformer":
        if eurocrops_ssl_source is None or eurocropsml_source is None or pretrained_weights is None:
            raise ValueError("pretrained EO fusion requires Presto sources and weights")
        return PretrainedEOFusionTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            eurocrops_ssl_source=eurocrops_ssl_source,
            eurocropsml_source=eurocropsml_source,
            pretrained_weights=pretrained_weights,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    if model_name == "transition_prior_revision_transformer":
        return FactorizedPriorRevisionTransformer(
            input_channels,
            num_classes,
            context_mean,
            context_std,
            use_context=use_context,
            use_transition_prior=True,
            d_model=d_model,
            heads=heads,
            layers=layers,
            feedforward=feedforward,
            dropout=dropout,
        )
    raise ValueError(f"unknown positive backbone: {model_name}")
