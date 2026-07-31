"""Cache validation and target logits at fixed calendar cutoffs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ptcr.models import build_leaf_model
from ptcr.packed_data import PackedEuroCropsDataset, build_scenario, collate_variable_sequences
from ptcr.train_leaf_baseline import _RemappedLabelsDataset

MONTH_ENDS = (30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364)


def _find_final_linear(model: nn.Module) -> nn.Linear:
    """The classification head's last Linear; its input is the penultimate rep."""
    head = getattr(model, "head", None)
    if isinstance(head, nn.Linear):
        return head
    if isinstance(head, nn.Sequential):
        for module in reversed(head):
            if isinstance(module, nn.Linear):
                return module
    linear = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            linear = module
    if linear is None:
        raise ValueError("model has no Linear layer to hook for features")
    return linear


class _FeatureCapture:
    """Forward-hook capture of the penultimate representation (input to the
    final classification Linear). Checkpoint-agnostic."""

    def __init__(self, model: nn.Module) -> None:
        self._linear = _find_final_linear(model)
        self._handle: object | None = None
        self.last: torch.Tensor | None = None

    def _hook(self, _module: nn.Module, inputs: tuple, _output: torch.Tensor) -> None:
        self.last = inputs[0]

    def attach(self) -> None:
        if self._handle is None:
            self._handle = self._linear.register_forward_hook(self._hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _checkpoint_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(
    path: Path,
    filenames: list[str],
    classes: tuple[str, ...],
    *,
    base_classes: tuple[str, ...] | None = None,
    base_to_level: np.ndarray | None = None,
) -> None:
    class_to_index = {code: index for index, code in enumerate(classes)}
    base_to_index = (
        {code: index for index, code in enumerate(base_classes)}
        if base_classes is not None
        else None
    )
    from ptcr.hcat import parse_parcel_filename

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "label_index", "hcat", "country", "nuts3"])
        for filename in filenames:
            key = parse_parcel_filename(filename)
            if base_to_index is not None and base_to_level is not None:
                base_index = base_to_index.get(key.hcat)
                label_index = -1 if base_index is None else int(base_to_level[base_index])
            else:
                label_index = class_to_index.get(key.hcat, -1)
            writer.writerow([filename, label_index, key.hcat, key.country, key.nuts3])


@torch.no_grad()
def _infer(
    model: nn.Module,
    dataset: Dataset,
    output: Path,
    batch_size: int,
    num_classes: int,
    device: torch.device,
    feature_output: Path | None = None,
    feature_dim: int | None = None,
) -> None:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_variable_sequences,
    )
    logits = np.lib.format.open_memmap(
        output,
        mode="w+",
        dtype=np.float16,
        shape=(len(dataset), len(MONTH_ENDS), num_classes),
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
        capture = _FeatureCapture(model)
        capture.attach()
    labels = np.empty(len(dataset), dtype=np.int16)
    model.eval()
    try:
        for time_index, cutoff in enumerate(MONTH_ENDS):
            offset = 0
            for data, dates, batch_labels in loader:
                data = data.to(device, non_blocking=True)
                dates = dates.to(device, non_blocking=True)
                valid = dates.ge(0) & dates.le(cutoff)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    batch_logits = model(data, dates, valid)
                stop = offset + len(data)
                logits[offset:stop, time_index] = batch_logits.float().cpu().numpy()
                if features is not None:
                    if capture is None or capture.last is None:
                        raise RuntimeError("feature hook did not fire")
                    features[offset:stop, time_index] = capture.last.float().cpu().numpy()
                if time_index == 0:
                    labels[offset:stop] = batch_labels.numpy()
                offset = stop
            logits.flush()
            if features is not None:
                features.flush()
            print(json.dumps({"output": str(output), "cutoff": cutoff, "samples": offset}), flush=True)
    finally:
        if capture is not None:
            capture.detach()
    np.save(output.with_name(output.stem.replace("logits", "labels") + ".npy"), labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--emit-features", action="store_true",
        help="also cache the penultimate representation (input to the final "
        "classification Linear) at every cutoff as {validation,target_test}"
        "_features.npy [N, T, d_model] float16",
    )
    args = parser.parse_args()

    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint_path = args.run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["classes"])
    scenario = build_scenario(
        config["scenario"], Path(config["source_split"]), Path(config["target_split"])
    )
    base_classes = scenario.classes
    base_to_level: np.ndarray | None = None
    if config.get("label_map"):
        level_spec = json.loads(Path(config["label_map"]).read_text(encoding="utf-8"))
        if tuple(level_spec["base_classes"]) != base_classes:
            raise ValueError("checkpoint label map does not match the configured scenario")
        if classes != tuple(level_spec["level_nodes"]):
            raise ValueError("checkpoint classes do not match the configured hierarchy level")
        base_to_level = np.asarray(level_spec["base_to_level"], dtype=np.int64)
    elif classes != scenario.classes:
        raise ValueError("checkpoint classes do not match the configured scenario")

    model_name = config.get("model", "transformer")
    model = build_leaf_model(
        model_name=model_name,
        input_channels=12,
        num_classes=len(classes),
        d_model=config["d_model"],
        heads=config["heads"],
        layers=config["layers"],
        feedforward=config["feedforward"],
        dropout=config.get("dropout", 0.1),
        kernel_size=config.get("kernel_size", 5),
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda:0")
    model.to(device)
    args.output.mkdir(parents=True, exist_ok=True)
    feature_dim = int(config["d_model"]) if args.emit_features else None
    feat_val = (args.output / "validation_features.npy") if args.emit_features else None
    feat_tgt = (args.output / "target_test_features.npy") if args.emit_features else None

    validation: Dataset = PackedEuroCropsDataset(
        Path(config["packed_root"]), scenario.validation_files, base_classes
    )
    target_test: Dataset = PackedEuroCropsDataset(
        Path(config["packed_root"]),
        scenario.test_files,
        base_classes,
        allow_unknown=scenario.open_target,
    )
    if base_to_level is not None:
        validation = _RemappedLabelsDataset(validation, base_to_level)
        target_test = _RemappedLabelsDataset(target_test, base_to_level)
    _infer(
        model,
        validation,
        args.output / "validation_logits.npy",
        args.batch_size,
        len(classes),
        device,
        feature_output=feat_val,
        feature_dim=feature_dim,
    )
    _infer(
        model,
        target_test,
        args.output / "target_test_logits.npy",
        args.batch_size,
        len(classes),
        device,
        feature_output=feat_tgt,
        feature_dim=feature_dim,
    )
    _write_manifest(
        args.output / "validation_manifest.csv",
        scenario.validation_files,
        classes,
        base_classes=base_classes if base_to_level is not None else None,
        base_to_level=base_to_level,
    )
    _write_manifest(
        args.output / "target_test_manifest.csv",
        scenario.test_files,
        classes,
        base_classes=base_classes if base_to_level is not None else None,
        base_to_level=base_to_level,
    )
    metadata = {
        "source_run": str(args.run_dir),
        "model": model_name,
        "scenario": config["scenario"],
        "open_target": scenario.open_target,
        "checkpoint_sha256": _checkpoint_hash(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "classes": classes,
        "base_classes": base_classes,
        "prohoc_level_index": config.get("prohoc_level_index"),
        "cutoff_days": MONTH_ENDS,
        "validation_samples": len(validation),
        "target_test_samples": len(target_test),
        "dtype": "float16",
        "features_emitted": args.emit_features,
        "feature_dim": feature_dim,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    print(json.dumps({"status": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
