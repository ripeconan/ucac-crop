"""Export auditable per-sample CatCrops logits from one frozen checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ptcr.catcrops_data import (
    PADDING_DAY,
    PackedCatCropsDataset,
    build_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.models import build_leaf_model

MONTH_ENDS = (30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _indices_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        canonical = np.asarray(values, dtype="<i8")
        digest.update(len(canonical).to_bytes(8, "little"))
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _find_final_linear(model: nn.Module) -> nn.Linear:
    """The classification head's last Linear — the penultimate representation
    is its input.  Works for the transformer (head is Linear over the CLS
    token) and the CNN/GRU heads (Sequential[LayerNorm, Linear], so the
    Linear's input is the layer-normalised masked pool)."""
    head = getattr(model, "head", None)
    if isinstance(head, nn.Linear):
        return head
    if isinstance(head, nn.Sequential):
        for module in reversed(head):
            if isinstance(module, nn.Linear):
                return module
    linear = None
    for module in model.modules():  # fallback: last Linear in traversal
        if isinstance(module, nn.Linear):
            linear = module
    if linear is None:
        raise ValueError("model has no Linear layer to hook for features")
    return linear


class _FeatureCapture:
    """Forward-hook capture of the penultimate representation (input to the
    final classification Linear).  Checkpoint-agnostic; the hook fires once
    per forward and stores the most recent feature batch in ``self.last``."""

    def __init__(self, model: nn.Module, dim: int) -> None:
        self.dim = dim
        self._linear = _find_final_linear(model)
        self._handle: Any = None
        self.last: torch.Tensor | None = None

    def _hook(
        self, _module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor
    ) -> None:
        self.last = inputs[0]

    def attach(self) -> None:
        if self._handle is None:
            self._handle = self._linear.register_forward_hook(self._hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _macro_f1(predictions: np.ndarray, labels: np.ndarray, classes: int) -> float:
    matrix = np.bincount(
        labels.astype(np.int64) * classes + predictions.astype(np.int64),
        minlength=classes * classes,
    ).reshape(classes, classes)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = true_positive / np.maximum(predicted, 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1[support > 0].mean())


def _metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    predictions = np.asarray(logits).argmax(axis=1)
    return {
        "accuracy": float((predictions == labels).mean()),
        "macro_f1": _macro_f1(predictions, labels, logits.shape[1]),
        "samples": len(labels),
    }


@torch.no_grad()
def _infer(
    model: nn.Module,
    dataset: PackedCatCropsDataset,
    output: Path,
    *,
    batch_size: int,
    classes: int,
    device: torch.device,
    output_dtype: np.dtype[Any],
    feature_output: Path | None = None,
    feature_dim: int | None = None,
) -> tuple[np.memmap, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_catcrops_sequences,
    )
    logits = np.lib.format.open_memmap(
        output,
        mode="w+",
        dtype=output_dtype,
        shape=(len(dataset), len(MONTH_ENDS), classes),
    )
    features: np.memmap | None = None
    capture: _FeatureCapture | None = None
    if feature_output is not None:
        if feature_dim is None:
            raise ValueError("feature_dim is required when feature_output is set")
        features = np.lib.format.open_memmap(
            feature_output,
            mode="w+",
            dtype=np.float16,
            shape=(len(dataset), len(MONTH_ENDS), feature_dim),
        )
        capture = _FeatureCapture(model, feature_dim)
        capture.attach()
    labels = np.empty(len(dataset), dtype=np.int16)
    model.eval()
    try:
        for time_index, cutoff in enumerate(MONTH_ENDS):
            offset = 0
            for data, dates, batch_labels in loader:
                data = data.to(device, non_blocking=True)
                dates = dates.to(device, non_blocking=True)
                valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
                with _autocast(device):
                    batch_logits = model(data, dates, valid)
                stop = offset + len(data)
                logits[offset:stop, time_index] = batch_logits.float().cpu().numpy()
                if features is not None:
                    if capture is None or capture.last is None:
                        raise RuntimeError("feature hook did not fire during forward")
                    if capture.last.shape[0] != len(data):
                        raise RuntimeError("feature batch size mismatch")
                    features[offset:stop, time_index] = (
                        capture.last.float().cpu().numpy()
                    )
                if time_index == 0:
                    labels[offset:stop] = batch_labels.numpy()
                offset = stop
            if offset != len(dataset):
                raise RuntimeError(f"inference wrote {offset} of {len(dataset)} rows")
            logits.flush()
            if features is not None:
                features.flush()
            print(
                json.dumps({"output": str(output), "cutoff": cutoff, "samples": offset}),
                flush=True,
            )
    finally:
        if capture is not None:
            capture.detach()
    return logits, labels


def _verify_source_split(run_dir: Path, train: np.ndarray, validation: np.ndarray) -> None:
    with np.load(run_dir / "split_indices.npz", allow_pickle=False) as artifact:
        if not np.array_equal(artifact["train"], train):
            raise ValueError("run checkpoint does not use the frozen source training split")
        if not np.array_equal(artifact["validation"], validation):
            raise ValueError("run checkpoint does not use the frozen source validation split")


def _reproduce_aggregate_metrics(
    run_dir: Path,
    validation_logits: np.ndarray,
    validation_labels: np.ndarray,
    target_logits: np.ndarray,
    target_labels: np.ndarray,
    target_mask: np.ndarray,
    *,
    tolerance: float,
) -> dict[str, Any]:
    reference = json.loads((run_dir / "prefix_metrics.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {"tolerance": tolerance, "validation": {}, "target_test": {}}
    for time_index, cutoff in enumerate(MONTH_ENDS):
        for split, values, labels, mask in (
            ("validation", validation_logits, validation_labels, np.ones(len(validation_labels), dtype=bool)),
            ("target_test", target_logits, target_labels, target_mask),
        ):
            observed = _metrics(np.asarray(values[mask, time_index]), labels[mask])
            expected = reference[split][str(cutoff)]
            differences = {
                metric: abs(float(observed[metric]) - float(expected[metric]))
                for metric in ("accuracy", "macro_f1")
            }
            if observed["samples"] != int(expected["samples"]):
                raise ValueError(f"{split}/{cutoff} sample count does not reproduce the run")
            if max(differences.values()) > tolerance:
                raise ValueError(
                    f"{split}/{cutoff} metrics differ after export: {differences}, tolerance={tolerance}"
                )
            result[split][str(cutoff)] = {"observed": observed, "absolute_difference": differences}
    result["status"] = "PASS"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--metric-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--resume-complete-logits",
        action="store_true",
        help="Finalize a failed post-inference run containing only both complete logit arrays",
    )
    parser.add_argument(
        "--emit-features",
        action="store_true",
        help=(
            "Also cache the penultimate representation (input to the final "
            "classification Linear) at every cutoff, as "
            "{validation,target_test}_features.npy [N, T, d_model] float16. "
            "Used by the LEAP-B fitted-Bellman policy head."
        ),
    )
    args = parser.parse_args()

    existing = set()
    if args.output.exists():
        existing = {path.name for path in args.output.iterdir()}
    resumable = {"validation_logits.npy", "target_test_logits.npy"}
    if existing and not (args.resume_complete_logits and existing == resumable):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")
    if not (args.run_dir / "_SUCCESS").is_file():
        raise ValueError("source run is incomplete")
    if args.batch_size < 1 or args.metric_tolerance < 0:
        raise ValueError("invalid batch size or metric tolerance")

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    packed_root = Path(config["packed_root"])
    split_seed = int(config.get("split_seed", 42))
    all_protocol = build_catcrops_protocol(packed_root, seed=split_seed, target_mode="all")
    exclude_protocol = build_catcrops_protocol(
        packed_root, seed=split_seed, target_mode="exclude_same_id"
    )
    _verify_source_split(
        args.run_dir, all_protocol.train_indices, all_protocol.validation_indices
    )

    checkpoint_path = args.run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = tuple(int(value) for value in checkpoint["classes"])
    if classes != all_protocol.classes:
        raise ValueError("checkpoint classes do not match the frozen CatCrops protocol")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    input_channels = 10 if config["features"] == "s2" else 11
    model = build_leaf_model(
        model_name=config["model"],
        input_channels=input_channels,
        num_classes=len(classes),
        d_model=int(config["d_model"]),
        layers=int(config["layers"]),
        heads=int(config["heads"]),
        feedforward=int(config["feedforward"]),
        dropout=float(config.get("dropout", 0.1)),
        kernel_size=int(config.get("kernel_size", 5)),
        date_encoding=config.get("date_encoding", "fourier"),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    validation = PackedCatCropsDataset(
        packed_root,
        all_protocol.validation_indices,
        classes,
        history=config["history"],
        features=config["features"],
    )
    target = PackedCatCropsDataset(
        packed_root,
        all_protocol.test_indices,
        classes,
        history=config["history"],
        features=config["features"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.emit_features and args.resume_complete_logits:
        raise ValueError("--emit-features requires fresh inference; incompatible with --resume-complete-logits")
    feature_dim = int(config["d_model"]) if args.emit_features else None
    if args.resume_complete_logits:
        validation_logits = np.load(args.output / "validation_logits.npy", mmap_mode="r")
        target_logits = np.load(args.output / "target_test_logits.npy", mmap_mode="r")
        expected_validation_shape = (len(validation), len(MONTH_ENDS), len(classes))
        expected_target_shape = (len(target), len(MONTH_ENDS), len(classes))
        if validation_logits.shape != expected_validation_shape or target_logits.shape != expected_target_shape:
            raise ValueError("resumed logit arrays have unexpected shapes")
        if validation_logits.dtype != np.dtype(args.dtype) or target_logits.dtype != np.dtype(args.dtype):
            raise ValueError("resumed logit arrays have unexpected dtype")
        raw_labels = np.load(packed_root / "labels.npy", mmap_mode="r")
        class_to_index = {label: index for index, label in enumerate(classes)}
        validation_labels = np.asarray(
            [class_to_index[int(raw_labels[row])] for row in all_protocol.validation_indices],
            dtype=np.int16,
        )
        target_labels = np.asarray(
            [class_to_index[int(raw_labels[row])] for row in all_protocol.test_indices],
            dtype=np.int16,
        )
    else:
        validation_logits, validation_labels = _infer(
            model,
            validation,
            args.output / "validation_logits.npy",
            batch_size=args.batch_size,
            classes=len(classes),
            device=device,
            output_dtype=np.dtype(args.dtype),
            feature_output=(
                args.output / "validation_features.npy" if args.emit_features else None
            ),
            feature_dim=feature_dim,
        )
        target_logits, target_labels = _infer(
            model,
            target,
            args.output / "target_test_logits.npy",
            batch_size=args.batch_size,
            classes=len(classes),
            device=device,
            output_dtype=np.dtype(args.dtype),
            feature_output=(
                args.output / "target_test_features.npy" if args.emit_features else None
            ),
            feature_dim=feature_dim,
        )

    exclude_mask = np.isin(all_protocol.test_indices, exclude_protocol.test_indices)
    if int(exclude_mask.sum()) != len(exclude_protocol.test_indices):
        raise RuntimeError("failed to derive the frozen exclude-same-ID target mask")
    reference_mask = (
        np.ones(len(target_labels), dtype=bool)
        if config["target_mode"] == "all"
        else exclude_mask
    )
    reproduction = _reproduce_aggregate_metrics(
        args.run_dir,
        validation_logits,
        validation_labels,
        target_logits,
        target_labels,
        reference_mask,
        tolerance=args.metric_tolerance,
    )

    labels = np.load(packed_root / "labels.npy", mmap_mode="r")
    regions = np.load(packed_root / "regions.npy", mmap_mode="r")
    parcel_ids = np.load(packed_root / "parcel_ids.npy", mmap_mode="r")
    arrays = {
        "validation_labels.npy": validation_labels,
        "target_test_labels.npy": target_labels,
        "validation_indices.npy": all_protocol.validation_indices,
        "target_test_indices.npy": all_protocol.test_indices,
        "target_exclude_same_id_mask.npy": exclude_mask,
        "validation_regions.npy": np.asarray(regions[all_protocol.validation_indices]),
        "target_test_regions.npy": np.asarray(regions[all_protocol.test_indices]),
        "validation_parcel_ids.npy": np.asarray(parcel_ids[all_protocol.validation_indices]),
        "target_test_parcel_ids.npy": np.asarray(parcel_ids[all_protocol.test_indices]),
        "validation_raw_labels.npy": np.asarray(labels[all_protocol.validation_indices]),
        "target_test_raw_labels.npy": np.asarray(labels[all_protocol.test_indices]),
    }
    for filename, values in arrays.items():
        np.save(args.output / filename, values)

    reproduction_path = args.output / "aggregate_reproduction.json"
    reproduction_path.write_text(json.dumps(reproduction, indent=2), encoding="utf-8")
    packed_manifest = json.loads((packed_root / "manifest.json").read_text(encoding="utf-8"))
    metadata = {
        "schema_version": 1,
        "source_run": str(args.run_dir),
        "model": config["model"],
        "history": config["history"],
        "features": config["features"],
        "seed": int(config["seed"]),
        "split_seed": split_seed,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "classes": list(classes),
        "class_names": packed_manifest.get(
            "class_names", {str(value): str(value) for value in classes}
        ),
        "cutoff_days": list(MONTH_ENDS),
        "validation_samples": len(validation),
        "target_test_samples": len(target),
        "target_exclude_same_id_samples": int(exclude_mask.sum()),
        "target_inference_population": "all",
        "source_train_validation_sha256": _indices_digest(
            all_protocol.train_indices, all_protocol.validation_indices
        ),
        "all_protocol_split_sha256": all_protocol.split_sha256,
        "exclude_protocol_split_sha256": exclude_protocol.split_sha256,
        "dtype": args.dtype,
        "features_emitted": args.emit_features,
        "feature_dim": feature_dim,
        "aggregate_reproduction": "PASS",
        "metric_reproduction_absolute_tolerance": args.metric_tolerance,
        "resumed_complete_logits": args.resume_complete_logits,
    }
    metadata_path = args.output / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    artifact_names = [
        "validation_logits.npy",
        "target_test_logits.npy",
        *arrays.keys(),
        "aggregate_reproduction.json",
        "metadata.json",
    ]
    if args.emit_features:
        artifact_names.extend(
            ["validation_features.npy", "target_test_features.npy"]
        )
    completion = {
        "status": "PASS",
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "artifacts": {
            name: {"bytes": (args.output / name).stat().st_size, "sha256": _sha256(args.output / name)}
            for name in artifact_names
        },
    }
    (args.output / "completion.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
