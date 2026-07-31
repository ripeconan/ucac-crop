"""Tree first-passage regularization for progressive representations.

The deployment rule is deliberately *not* learned here.  A leaf posterior is
still decoded by the existing same-tree HSC rule and certified by the existing
LTT evaluator.  This module only changes representation learning: across a
set of observed prefixes, it penalizes the smooth maximum advantage of every
wrong sibling branch over the label-consistent branch.

That pathwise maximum matters for irreversible prediction.  Averaging a
hierarchical loss independently over prefixes can hide one early, catastrophic
branch crossing; once published, that crossing cannot be repaired later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class FirstPassageMetrics:
    loss: torch.Tensor
    first_passage: torch.Tensor
    reversal: torch.Tensor
    soft_information: torch.Tensor
    mean_margin: torch.Tensor
    negative_margin_rate: torch.Tensor


class TreeBranchLayout(nn.Module):
    """Vectorized label-path layout for all branching nodes in one tree."""

    def __init__(self, hierarchy: Any) -> None:
        super().__init__()
        descendants = np.asarray(hierarchy.descendants, dtype=bool)
        information = np.asarray(hierarchy.information_coverage, dtype=np.float32)
        depths = np.asarray(hierarchy.depths, dtype=np.int64)
        parents = sorted(
            (node for node in range(hierarchy.n_nodes) if len(hierarchy.children[node]) > 1),
            key=lambda node: (int(depths[node]), int(node)),
        )
        if not parents:
            raise ValueError("hierarchy has no branching node")
        max_children = max(len(hierarchy.children[node]) for node in parents)
        child_indices = np.zeros((len(parents), max_children), dtype=np.int64)
        child_valid = np.zeros((len(parents), max_children), dtype=bool)
        for parent_index, parent in enumerate(parents):
            children = tuple(int(value) for value in hierarchy.children[parent])
            child_indices[parent_index, : len(children)] = children
            child_valid[parent_index, : len(children)] = True

        n_classes = descendants.shape[1]
        true_child_slot = np.full((n_classes, len(parents)), -1, dtype=np.int64)
        active = np.zeros((n_classes, len(parents)), dtype=bool)
        information_gain = np.zeros((n_classes, len(parents)), dtype=np.float32)
        for label in range(n_classes):
            for parent_index, parent in enumerate(parents):
                if not descendants[parent, label]:
                    continue
                matches = [
                    slot
                    for slot, child in enumerate(hierarchy.children[parent])
                    if descendants[int(child), label]
                ]
                if len(matches) != 1:
                    raise ValueError("each label path must use exactly one child per active parent")
                slot = matches[0]
                child = int(hierarchy.children[parent][slot])
                true_child_slot[label, parent_index] = slot
                active[label, parent_index] = True
                information_gain[label, parent_index] = max(
                    0.0, float(information[child] - information[parent])
                )

        self.n_classes = n_classes
        self.n_nodes = int(hierarchy.n_nodes)
        self.register_buffer(
            "descendants", torch.from_numpy(descendants.astype(np.float32)), persistent=False
        )
        self.register_buffer("parents", torch.as_tensor(parents, dtype=torch.long), persistent=False)
        self.register_buffer(
            "child_indices", torch.from_numpy(child_indices), persistent=False
        )
        self.register_buffer("child_valid", torch.from_numpy(child_valid), persistent=False)
        self.register_buffer(
            "true_child_slot", torch.from_numpy(true_child_slot), persistent=False
        )
        self.register_buffer("active", torch.from_numpy(active), persistent=False)
        self.register_buffer(
            "information_gain", torch.from_numpy(information_gain), persistent=False
        )

    def branch_margins(
        self, posterior: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return true-minus-best-sibling conditional mass margins.

        ``posterior`` has shape ``[batch, prefix, class]``.  The returned
        tensors have shape ``[batch, prefix, branching_parent]`` for margins
        and ``[batch, branching_parent]`` for the active mask/information gain.
        """

        if posterior.ndim != 3 or posterior.shape[-1] != self.n_classes:
            raise ValueError("posterior must have shape [batch, prefix, class]")
        if labels.shape != (posterior.shape[0],):
            raise ValueError("labels must have shape [batch]")
        if labels.dtype != torch.long:
            labels = labels.long()

        node_mass = posterior.float() @ self.descendants.T
        parent_mass = node_mass[:, :, self.parents].clamp_min(1e-8)
        child_mass = node_mass[:, :, self.child_indices]
        conditional = child_mass / parent_mass.unsqueeze(-1)

        slots = self.true_child_slot[labels]
        active = self.active[labels]
        safe_slots = slots.clamp_min(0)
        gather_index = safe_slots[:, None, :, None].expand(
            posterior.shape[0], posterior.shape[1], len(self.parents), 1
        )
        true_mass = conditional.gather(-1, gather_index).squeeze(-1)

        slot_ids = torch.arange(
            self.child_indices.shape[1], device=posterior.device
        )[None, None, None, :]
        competitor_valid = self.child_valid[None, None] & (
            slot_ids != safe_slots[:, None, :, None]
        )
        competitor = conditional.masked_fill(~competitor_valid, -torch.inf).amax(dim=-1)
        margins = true_mass - competitor
        margins = torch.where(active[:, None], margins, torch.zeros_like(margins))
        return margins, active, self.information_gain[labels]


def _masked_logmeanexp(values: torch.Tensor, mask: torch.Tensor, dim: tuple[int, ...]) -> torch.Tensor:
    masked = values.masked_fill(~mask, -torch.inf)
    counts = mask.sum(dim=dim).clamp_min(1)
    return torch.logsumexp(masked, dim=dim) - counts.log()


def first_passage_objective(
    posterior: torch.Tensor,
    labels: torch.Tensor,
    layout: TreeBranchLayout,
    *,
    cutoff_fractions: torch.Tensor,
    margin_start: float = 0.0,
    margin_end: float = 0.15,
    smooth_temperature: float = 0.10,
    reversal_weight: float = 0.10,
) -> FirstPassageMetrics:
    """Smooth pathwise surrogate for an irreversible wrong-branch crossing.

    The first-passage term is a log-mean-exp over *both* prefixes and active
    tree edges.  Consequently one bad early edge cannot be averaged away by
    many easy late prefixes.  The small reversal term discourages already
    acquired true-branch margins from disappearing at a later prefix.
    """

    if smooth_temperature <= 0 or not math.isfinite(smooth_temperature):
        raise ValueError("smooth_temperature must be finite and positive")
    if cutoff_fractions.shape != (posterior.shape[1],):
        raise ValueError("cutoff_fractions must match the prefix dimension")
    if not 0 <= margin_start <= margin_end:
        raise ValueError("expected 0 <= margin_start <= margin_end")

    margins, active, information_gain = layout.branch_margins(posterior, labels)
    active_time = active[:, None, :].expand_as(margins)
    target = margin_start + (margin_end - margin_start) * cutoff_fractions
    target = target[None, :, None] * information_gain[:, None, :].clamp_min(1e-3)
    wrong_advantage = -margins + target
    smooth_max = smooth_temperature * _masked_logmeanexp(
        wrong_advantage / smooth_temperature,
        active_time,
        dim=(1, 2),
    )
    first_passage = F.softplus(smooth_max / smooth_temperature) * smooth_temperature

    if posterior.shape[1] > 1:
        adjacent_active = active_time[:, 1:] & active_time[:, :-1]
        deterioration = F.relu(margins[:, :-1] - margins[:, 1:])
        reversal = (
            deterioration.masked_fill(~adjacent_active, 0.0).sum(dim=(1, 2))
            / adjacent_active.sum(dim=(1, 2)).clamp_min(1)
        )
    else:
        reversal = torch.zeros_like(first_passage)

    # Parents were stored in increasing tree depth.  Inactive parents act as
    # multiplicative identities, so the cumulative product is exactly over
    # each sample's true root-to-leaf path.  The information gains telescope
    # to one at a leaf.  This is a threshold-free, differentiable proxy for
    # correct hierarchical information; the caller decides its trade-off
    # against the first-passage barrier.
    true_branch_gate = torch.sigmoid(margins / smooth_temperature)
    path_success = torch.cumprod(
        torch.where(active_time, true_branch_gate, torch.ones_like(true_branch_gate)),
        dim=2,
    )
    soft_information = (
        path_success * information_gain[:, None, :] * active_time
    ).sum(dim=2).mean()

    active_values = margins.masked_select(active_time)
    if active_values.numel() == 0:
        raise ValueError("batch has no active label-path branch")
    mean_margin = active_values.mean()
    negative_margin_rate = (active_values < 0).float().mean()
    fp_mean = first_passage.mean()
    reversal_mean = reversal.mean()
    return FirstPassageMetrics(
        loss=fp_mean + reversal_weight * reversal_mean,
        first_passage=fp_mean,
        reversal=reversal_mean,
        soft_information=soft_information,
        mean_margin=mean_margin,
        negative_margin_rate=negative_margin_rate,
    )
