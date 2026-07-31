"""Source-only audit of path-local expert revision on the crop hierarchy.

This is a post-hoc mechanism probe, not a confirmatory result.  It reuses the
frozen stable-prior expert, dynamic expert and cumulative rotation gate.  The
gate may revise child probabilities only along the previous-crop path; after
the first divergent branch, the dynamic expert supplies the remaining
conditionals.  This avoids mixing unrelated leaf probabilities globally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ptcr.confusion_tree import FlatLabelTree, load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.train_catcrops_first_passage import (
    _leaf_metrics,
    _margin_metrics,
    _select_hsc_threshold,
    _softmax,
    _trajectory_metrics,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hierarchical_path_graft(
    hierarchy: FlatLabelTree,
    stable: np.ndarray,
    dynamic: np.ndarray,
    revision_probability: np.ndarray,
    previous_class: np.ndarray,
    *,
    hard: bool,
) -> np.ndarray:
    """Graft dynamic conditionals below the prior path's conflict point."""

    stable = np.asarray(stable, dtype=np.float64)
    dynamic = np.asarray(dynamic, dtype=np.float64)
    revision = np.asarray(revision_probability, dtype=np.float64)
    previous = np.asarray(previous_class, dtype=np.int64) - 1
    if stable.shape != dynamic.shape or stable.ndim != 3:
        raise ValueError("expert posteriors must share [sample, prefix, class] shape")
    if revision.shape != stable.shape[:2] or previous.shape != stable.shape[:1]:
        raise ValueError("gate or previous-crop shape is incompatible with experts")
    if hard:
        revision = (revision >= 0.5).astype(np.float64)
    known = (previous >= 0) & (previous < hierarchy.n_classes)

    log_posterior = np.zeros_like(stable)
    descendants = np.asarray(hierarchy.descendants, dtype=np.float64)
    for node, children in enumerate(hierarchy.children):
        if not children:
            continue
        child_descendants = descendants[np.asarray(children)]
        stable_mass = np.einsum("btc,kc->btk", stable, child_descendants)
        dynamic_mass = np.einsum("btc,kc->btk", dynamic, child_descendants)
        stable_conditional = stable_mass / stable_mass.sum(axis=-1, keepdims=True).clip(1e-12)
        dynamic_conditional = dynamic_mass / dynamic_mass.sum(axis=-1, keepdims=True).clip(1e-12)

        node_on_prior_path = np.zeros(len(previous), dtype=bool)
        node_on_prior_path[known] = hierarchy.descendants[node, previous[known]]
        weight = np.where(node_on_prior_path[:, None], revision, 1.0)
        # Unknown previous crops retain the matched stable expert.
        weight = np.where(known[:, None], weight, 0.0)
        conditional = (
            (1.0 - weight[..., None]) * stable_conditional
            + weight[..., None] * dynamic_conditional
        ).clip(1e-12)
        for child_slot, child in enumerate(children):
            leaves = hierarchy.descendants[child].astype(bool)
            log_posterior[..., leaves] += np.log(conditional[..., child_slot, None])

    posterior = np.exp(log_posterior - log_posterior.max(axis=-1, keepdims=True))
    return (posterior / posterior.sum(axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable-dir", type=Path, required=True)
    parser.add_argument("--dynamic-dir", type=Path, required=True)
    parser.add_argument("--gate-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk-limit", type=float, default=0.08)
    parser.add_argument("--gate-train-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=20260728)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")

    hierarchy, _ = load_tree_artifact(args.tree_artifact)
    layout = TreeBranchLayout(hierarchy)
    stable_file = np.load(args.stable_dir / "source_prefix_logits.npz")
    dynamic_file = np.load(args.dynamic_dir / "source_prefix_logits.npz")
    gate_file = np.load(args.gate_dir / "source_prefix_logits.npz")
    partition = np.load(args.stable_dir / "source_development_partition.npz")
    context = np.load(args.context_root / "context.npy", mmap_mode="r")

    prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for split, index_key in (
        ("selection", "selection_indices"),
        ("evaluation", "heldout_source_indices"),
    ):
        labels = stable_file[f"{split}_labels"].astype(np.int64)
        if not np.array_equal(labels, dynamic_file[f"{split}_labels"]):
            raise ValueError(f"{split} labels differ between experts")
        previous = np.asarray(context[partition[index_key], 0], dtype=np.int64)
        prepared[split] = (
            _softmax(stable_file[f"{split}_logits"]),
            _softmax(dynamic_file[f"{split}_logits"]),
            gate_file[f"{split}_rotation_probability"],
            previous,
        )

    order = np.random.default_rng(args.split_seed).permutation(len(prepared["selection"][0]))
    boundary = int(args.gate_train_fraction * len(order))
    select_index = order[boundary:]
    selection_labels = stable_file["selection_labels"][select_index]
    candidates = []
    for hard in (False, True):
        posterior = hierarchical_path_graft(
            hierarchy,
            *(value[select_index] for value in prepared["selection"][:3]),
            prepared["selection"][3][select_index],
            hard=hard,
        )
        threshold, _ = _select_hsc_threshold(
            hierarchy, posterior, selection_labels, risk_limit=args.risk_limit
        )
        metrics = _trajectory_metrics(hierarchy, posterior, selection_labels, threshold)
        candidates.append({"mode": "hard" if hard else "soft", "threshold": threshold, **metrics})
    feasible = [row for row in candidates if row["wrong"] <= args.risk_limit + 1e-12]
    selected = max(feasible, key=lambda row: (row["aucst"], -row["wrong"]))

    evaluation_labels = stable_file["evaluation_labels"].astype(np.int64)
    evaluation = hierarchical_path_graft(
        hierarchy,
        *prepared["evaluation"][:3],
        prepared["evaluation"][3],
        hard=selected["mode"] == "hard",
    )
    result = {
        "method": "hierarchical_path_local_expert_graft",
        "claim_status": "source_only_posthoc_mechanism_probe",
        "selection_candidates": candidates,
        "selected_mode": selected["mode"],
        "heldout_source_evaluation": {
            "hsc": _trajectory_metrics(
                hierarchy, evaluation, evaluation_labels, selected["threshold"]
            ),
            "leaf": _leaf_metrics(evaluation, evaluation_labels),
            "branch_margin": _margin_metrics(layout, evaluation, evaluation_labels),
        },
        "provenance": {
            "target_data_read": False,
            "stable_logits_sha256": _sha256(args.stable_dir / "source_prefix_logits.npz"),
            "dynamic_logits_sha256": _sha256(args.dynamic_dir / "source_prefix_logits.npz"),
            "gate_logits_sha256": _sha256(args.gate_dir / "source_prefix_logits.npz"),
            "tree_artifact_sha256": _sha256(args.tree_artifact),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
