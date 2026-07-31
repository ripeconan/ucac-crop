"""Frozen retrospective target evaluation for source-selected positive models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.catcrops_context import PackedCatCropsContextDataset
from ptcr.catcrops_data import build_catcrops_protocol
from ptcr.confusion_tree import load_tree_artifact
from ptcr.first_passage_representation import TreeBranchLayout
from ptcr.positive_backbones import build_positive_backbone
from ptcr.train_catcrops_baseline import MONTH_ENDS
from ptcr.train_catcrops_first_passage import (
    _indices_hash,
    _infer_prefixes,
    _leaf_metrics,
    _margin_metrics,
    _sha256,
    _softmax,
    _trajectory_for_threshold,
    _trajectory_metrics,
)
from ptcr.train_catcrops_positive import _loader
from ptcr.tseg import _desc_and_info, per_sample_aucst_hierarchical


def _per_parcel_metrics(
    hierarchy: Any,
    layout: TreeBranchLayout,
    logits: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, np.ndarray]:
    posterior = _softmax(logits)
    trajectory = _trajectory_for_threshold(hierarchy, posterior, threshold)
    descendants, information = _desc_and_info(hierarchy)
    correct = descendants[trajectory, labels[:, None]]
    values = torch.from_numpy(np.asarray(posterior, dtype=np.float32))
    targets = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    margins, active, _ = layout.cpu().branch_margins(values, targets)
    margin_mask = active[:, None].expand_as(margins)
    wrong_advantage = ((margins < 0) & margin_mask).any(dim=(1, 2)).numpy()
    return {
        "aucst": per_sample_aucst_hierarchical(
            hierarchy, trajectory, labels, list(MONTH_ENDS)
        ).astype(np.float32),
        "wrong": (~correct).mean(axis=1, dtype=np.float64).astype(np.float32),
        "final_information": information[trajectory[:, -1]].astype(np.float32),
        "final_leaf_accuracy": (logits[:, -1].argmax(axis=-1) == labels).astype(
            np.float32
        ),
        "wrong_branch_advantage_rate": wrong_advantage.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--tree-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite target evaluation: {args.output}")
    if not (args.run_dir / "_SUCCESS").is_file():
        raise ValueError("source-selected run is incomplete")

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    source_result = json.loads(
        (args.run_dir / "development_result.json").read_text(encoding="utf-8")
    )
    if source_result.get("provenance", {}).get("target_data_read") is not False:
        raise ValueError("source result does not prove target_data_read=false")
    if config["model"] not in {
        "context_transformer",
        "counterfactual_prior_transformer",
    } or config["context"] != "static":
        raise ValueError(
            "this frozen target evaluator is restricted to supported static context Transformers"
        )

    context_manifest = json.loads(
        (args.context_root / "manifest.json").read_text(encoding="utf-8")
    )
    if context_manifest.get("target_context_available") is not True:
        raise ValueError("target ancillary context is unavailable")
    if context_manifest.get("target_labels_used") is not False:
        raise ValueError("target context pack indicates label use")

    packed_root = Path(config["packed_root"])
    protocol = build_catcrops_protocol(
        packed_root,
        validation_fraction=0.2,
        seed=int(config["split_seed"]),
        target_mode=str(config["target_mode"]),
    )
    checkpoint_path = args.run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = tuple(int(value) for value in checkpoint["classes"])
    if classes != protocol.classes or tuple(config["classes"]) != protocol.classes:
        raise ValueError("checkpoint/config classes differ from frozen target protocol")
    if _sha256(checkpoint_path) != source_result["provenance"]["checkpoint_sha256"]:
        raise ValueError("checkpoint hash differs from source development result")

    hierarchy, _ = load_tree_artifact(args.tree_artifact)
    layout = TreeBranchLayout(hierarchy)
    context_mean = tuple(
        float(value) for value in config["context_continuous_mean_source_train"]
    )
    context_std = tuple(
        float(value) for value in config["context_continuous_std_source_train"]
    )
    model = build_positive_backbone(
        config["model"],
        10 if config["features"] == "s2" else 11,
        len(classes),
        layout,
        context_mean,
        context_std,
        use_context=True,
        history=config["history"],
        d_model=int(config["d_model"]),
        layers=int(config["layers"]),
        heads=int(config["heads"]),
        feedforward=int(config["feedforward"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model.to(device)

    dataset = PackedCatCropsContextDataset(
        packed_root,
        args.context_root,
        protocol.test_indices,
        classes,
        history=config["history"],
        features=config["features"],
    )
    loader = _loader(
        dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        device=device,
    )
    logits, labels = _infer_prefixes(model, loader, device)
    threshold = float(source_result["threshold_selection"]["selected_threshold"])
    posterior = _softmax(logits)
    target_evaluation = {
        "hsc": _trajectory_metrics(hierarchy, posterior, labels, threshold),
        "leaf": _leaf_metrics(logits, labels),
        "branch_margin": _margin_metrics(layout, posterior, labels),
    }
    per_parcel = _per_parcel_metrics(
        hierarchy, layout, logits, labels, threshold
    )
    context = np.load(args.context_root / "context.npy", mmap_mode="r")
    previous_class = np.asarray(context[protocol.test_indices, 0], dtype=np.int16)
    strata = {
        "all": np.ones(len(labels), dtype=bool),
        "previous_unknown": previous_class == 0,
        "previous_same_as_current": previous_class == labels + 1,
        "previous_differs_from_current": (previous_class > 0)
        & (previous_class != labels + 1),
    }
    target_evaluation["strata"] = {
        name: {
            "samples": int(mask.sum()),
            **{
                metric: float(values[mask].mean())
                for metric, values in per_parcel.items()
            },
        }
        for name, mask in strata.items()
    }

    args.output.mkdir(parents=True)
    np.savez_compressed(
        args.output / "target_per_parcel_metrics.npz",
        target_indices=np.asarray(protocol.test_indices, dtype=np.int64),
        labels=np.asarray(labels, dtype=np.int16),
        previous_class=previous_class,
        **per_parcel,
    )
    result = {
        "experiment": "frozen source-selected CatCrops 2023 retrospective stress test",
        "run_dir": str(args.run_dir),
        "model_seed": int(config["seed"]),
        "history": config["history"],
        "source_risk_limit": float(config["source_risk_limit"]),
        "fixed_source_selected_threshold": threshold,
        "target_evaluation": target_evaluation,
        "provenance": {
            "target_data_read": True,
            "target_role": "retrospective_stress_test_only",
            "target_used_for_training": False,
            "target_used_for_checkpoint_selection": False,
            "target_used_for_threshold_selection": False,
            "target_context_metadata_read": True,
            "target_context_labels_used": False,
            "target_mode": protocol.target_mode,
            "target_indices_sha256": _indices_hash(protocol.test_indices),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "source_result_sha256": _sha256(
                args.run_dir / "development_result.json"
            ),
            "context_manifest_sha256": _sha256(args.context_root / "manifest.json"),
            "tree_artifact_sha256": _sha256(args.tree_artifact),
        },
    }
    (args.output / "target_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", **result["provenance"]}))


if __name__ == "__main__":
    main()
