#!/usr/bin/env python3
"""Export frozen CatCrops current-only prefix logits for hazard replication.

This is intentionally separate from all historical CatCrops evaluators.  It
supports the source-only fit/calibration artifact and the later retrospective
2023 evaluation artifact without changing an earlier experiment entry point.

The selected backbone is ``current_year/none/S2``.  A five-column all-zero
context tensor is passed to the model because the compute-matched Transformer
has a context-token argument even when its context encoder is frozen to the
learned null token.  Consequently target ancillary context is not a model
input; ``context.npy`` is read only after inference to recover the declared
previous-crop covariate needed by the frozen history-prior construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .catcrops_data import (
    PackedCatCropsDataset,
    build_catcrops_protocol,
    build_source_catcrops_protocol,
    collate_catcrops_sequences,
)
from .confusion_tree import load_tree_artifact, tree_fingerprint
from .first_passage_representation import TreeBranchLayout
from .positive_backbones import build_positive_backbone
from .train_catcrops_baseline import MONTH_ENDS
from .train_catcrops_first_passage import _infer_prefixes, pilot_partition


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def git_commit() -> str:
    frozen = os.environ.get("PTCR_CODE_COMMIT", "").strip()
    if frozen:
        if len(frozen) != 40 or any(ch not in "0123456789abcdef" for ch in frozen.lower()):
            raise ValueError("PTCR_CODE_COMMIT must be a full 40-character Git SHA")
        return frozen.lower()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class NullContextDataset(Dataset[tuple[torch.Tensor, ...]]):
    """Wrap the current-season temporal pack with an explicit null context."""

    def __init__(
        self,
        packed_root: Path,
        indices: np.ndarray,
        classes: tuple[int, ...],
    ) -> None:
        self.temporal = PackedCatCropsDataset(
            packed_root,
            np.asarray(indices, dtype=np.int64),
            classes,
            history="current_year",
            features="s2",
        )

    def __len__(self) -> int:
        return len(self.temporal)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        data, dates, label = self.temporal[index]
        return data, dates, label, torch.zeros(5, dtype=torch.float32)


def collate_null_context(batch: list[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, ...]:
    temporal = [(data, dates, label) for data, dates, label, _ in batch]
    data, dates, labels = collate_catcrops_sequences(temporal)
    return data, dates, labels, torch.zeros((len(batch), 5), dtype=torch.float32)


def _loader(
    dataset: Dataset[tuple[torch.Tensor, ...]],
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        collate_fn=collate_null_context,
    )


def _load_model(
    run_dir: Path,
    tree_artifact: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, tuple[int, ...], dict[str, Any], dict[str, Any]]:
    if not (run_dir / "_SUCCESS").is_file():
        raise ValueError(f"incomplete source run: {run_dir}")
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "best.pt"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    frozen = {
        "model": "context_transformer",
        "history": "current_year",
        "context": "none",
        "features": "s2",
        "split_seed": 42,
        "pilot_split_seed": 20260728,
        "source_risk_limit": 0.06,
        "d_model": 128,
        "layers": 3,
        "heads": 8,
        "feedforward": 512,
        "dropout": 0.1,
    }
    mismatched = {key: (config.get(key), value) for key, value in frozen.items()
                  if config.get(key) != value}
    if mismatched:
        raise ValueError(f"run violates frozen current-only configuration: {mismatched}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = tuple(int(value) for value in checkpoint["classes"])
    hierarchy, _ = load_tree_artifact(tree_artifact)
    if hierarchy.n_classes != len(classes):
        raise ValueError("tree and checkpoint class counts differ")
    layout = TreeBranchLayout(hierarchy)
    model = build_positive_backbone(
        str(config["model"]),
        10,
        len(classes),
        layout,
        tuple(float(value) for value in config["context_continuous_mean_source_train"]),
        tuple(float(value) for value in config["context_continuous_std_source_train"]),
        use_context=False,
        history="current_year",
        d_model=int(config["d_model"]),
        layers=int(config["layers"]),
        heads=int(config["heads"]),
        feedforward=int(config["feedforward"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    provenance = {
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config_sha256": sha256_file(config_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "tree_fingerprint": tree_fingerprint(hierarchy),
    }
    return model, classes, config, provenance


def _infer(
    model: torch.nn.Module,
    packed_root: Path,
    indices: np.ndarray,
    classes: tuple[int, ...],
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = NullContextDataset(packed_root, indices, classes)
    return _infer_prefixes(
        model,
        _loader(dataset, batch_size=batch_size, workers=workers, device=device),
        device,
    )


def _metadata_arrays(
    packed_root: Path,
    context_root: Path,
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    context_manifest = json.loads((context_root / "manifest.json").read_text(encoding="utf-8"))
    if context_manifest.get("target_labels_used") is not False:
        raise ValueError("context provenance does not prove target_labels_used=false")
    context = np.load(context_root / "context.npy", mmap_mode="r")
    labels = np.load(packed_root / "labels.npy", mmap_mode="r")
    regions = np.load(packed_root / "regions.npy", mmap_mode="r")
    parcel_ids = np.load(packed_root / "parcel_ids.npy", mmap_mode="r")
    return {
        "raw_labels": np.asarray(labels[indices], dtype=np.int32),
        "regions": np.asarray(regions[indices], dtype=np.int16),
        "parcel_ids": np.asarray(parcel_ids[indices], dtype=np.int64),
        "previous_class": np.asarray(context[indices, 0], dtype=np.int16),
    }


def export(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    packed_root = Path(args.packed_root)
    context_root = Path(args.context_root)
    tree_artifact = Path(args.tree_artifact)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, classes, config, model_provenance = _load_model(run_dir, tree_artifact, device)

    if args.scope == "source":
        protocol = build_source_catcrops_protocol(
            packed_root, validation_fraction=0.2, seed=int(config["split_seed"])
        )
        partition = np.load(run_dir / "source_development_partition.npz")
        selection = np.asarray(partition["selection_indices"], dtype=np.int64)
        evaluation = np.asarray(partition["heldout_source_indices"], dtype=np.int64)
        expected_selection, expected_evaluation = pilot_partition(
            protocol.validation_indices,
            seed=int(config["pilot_split_seed"]),
            selection_fraction=float(config["selection_fraction"]),
        )
        if not np.array_equal(selection, expected_selection) or not np.array_equal(
            evaluation, expected_evaluation
        ):
            raise ValueError("run partition differs from frozen source protocol")
        indices = np.concatenate([protocol.train_indices, selection, evaluation])
        roles = np.concatenate([
            np.full(len(protocol.train_indices), "train", dtype="U10"),
            np.full(len(selection), "selection", dtype="U10"),
            np.full(len(evaluation), "evaluation", dtype="U10"),
        ])
        if len(np.unique(indices)) != len(indices):
            raise AssertionError("source train/selection/evaluation roles overlap")
        target_data_read = False
        protocol_hash = protocol.split_sha256
        target_mode = "not_applicable"
    else:
        protocol = build_catcrops_protocol(
            packed_root,
            validation_fraction=0.2,
            seed=int(config["split_seed"]),
            target_mode=str(args.target_mode),
        )
        indices = np.asarray(protocol.test_indices, dtype=np.int64)
        roles = np.full(len(indices), "target", dtype="U10")
        target_data_read = True
        protocol_hash = protocol.split_sha256
        target_mode = protocol.target_mode

    logits, inferred_labels = _infer(
        model,
        packed_root,
        indices,
        classes,
        batch_size=args.batch_size,
        workers=args.workers,
        device=device,
    )
    metadata_arrays = _metadata_arrays(packed_root, context_root, indices)
    class_to_index = {value: index for index, value in enumerate(classes)}
    expected_labels = np.asarray(
        [class_to_index[int(value)] for value in metadata_arrays["raw_labels"]], dtype=np.int64
    )
    if not np.array_equal(inferred_labels, expected_labels):
        raise AssertionError("inferred labels differ from packed metadata")
    if logits.shape != (len(indices), len(MONTH_ENDS), len(classes)):
        raise AssertionError(f"unexpected prefix-logit shape: {logits.shape}")

    output.mkdir(parents=True, exist_ok=False)
    cache_path = output / "prefix_logits.npz"
    np.savez_compressed(
        cache_path,
        logits=np.asarray(logits, dtype=np.float16),
        labels=expected_labels.astype(np.int16),
        previous_class=metadata_arrays["previous_class"],
        roles=roles,
        regions=metadata_arrays["regions"],
        parcel_ids=metadata_arrays["parcel_ids"],
        raw_indices=np.asarray(indices, dtype=np.int64),
        raw_labels=metadata_arrays["raw_labels"],
        classes=np.asarray(classes, dtype=np.int32),
        cutoff_days=np.asarray(MONTH_ENDS, dtype=np.int16),
    )
    metadata = {
        "schema_version": 1,
        "experiment": "CatCrops frozen hazard-veto prefix export",
        "scope": args.scope,
        "target_mode": target_mode,
        "seed": int(config["seed"]),
        "classes": list(classes),
        "n_samples": len(indices),
        "role_counts": {role: int((roles == role).sum()) for role in np.unique(roles)},
        "cutoff_days": list(MONTH_ENDS),
        "protocol_split_sha256": protocol_hash,
        "raw_indices_sha256": array_sha256(indices),
        "cache_sha256": sha256_file(cache_path),
        "target_data_read": target_data_read,
        "target_used_for_selection": False,
        "model_inputs": "current-year Sentinel-2 plus learned null context token",
        "previous_crop_use": "post-inference history-prior construction only",
        "provenance": {
            **model_provenance,
            "tree_sha256": sha256_file(tree_artifact),
            "packed_manifest_sha256": sha256_file(packed_root / "manifest.json"),
            "context_manifest_sha256": sha256_file(context_root / "manifest.json"),
            "exporter_sha256": sha256_file(Path(__file__)),
            "code_commit": git_commit(),
        },
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return metadata


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--packed-root", type=Path, required=True)
    ap.add_argument("--context-root", type=Path, required=True)
    ap.add_argument("--tree-artifact", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scope", choices=("source", "target"), required=True)
    ap.add_argument("--target-mode", choices=("exclude_same_id", "all"),
                    default="exclude_same_id")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    result = export(parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
