"""Leak-safe access to the frozen retained-only ZueriCrop pack."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ptcr.pack_zuericrop_retained import (
    FROZEN_PROTOCOL_NAME,
    FROZEN_SPLIT_SHA256,
    GEO_PURGED_PROTOCOL_NAME,
    remap_mask,
)

Role = Literal["train", "validation", "test"]


def fold_roles(folds: np.ndarray, test_fold: int) -> dict[str, np.ndarray]:
    assignment = np.asarray(folds, dtype=np.int64)
    if assignment.ndim != 1 or (assignment < 0).any() or (assignment >= 5).any():
        raise ValueError("fold assignments must be a vector in [0, 4]")
    if test_fold not in range(5):
        raise ValueError("test_fold must be in [0, 4]")
    validation_fold = (test_fold + 1) % 5
    return {
        "train": np.flatnonzero((assignment != test_fold) & (assignment != validation_fold)),
        "validation": np.flatnonzero(assignment == validation_fold),
        "test": np.flatnonzero(assignment == test_fold),
    }


def audit_role_isolation(
    folds: np.ndarray, components: np.ndarray, test_fold: int
) -> dict[str, Any]:
    roles = fold_roles(folds, test_fold)
    groups = np.asarray(components)
    if groups.shape != np.asarray(folds).shape:
        raise ValueError("component IDs must match fold assignments")
    component_sets = {role: set(map(int, groups[index])) for role, index in roles.items()}
    overlaps = {
        "train_validation": len(component_sets["train"] & component_sets["validation"]),
        "train_test": len(component_sets["train"] & component_sets["test"]),
        "validation_test": len(component_sets["validation"] & component_sets["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"connected-component leakage across roles: {overlaps}")
    return {
        "test_fold": test_fold,
        "validation_fold": (test_fold + 1) % 5,
        "role_samples": {role: len(index) for role, index in roles.items()},
        "role_components": {role: len(values) for role, values in component_sets.items()},
        "component_overlap": overlaps,
    }


class ZueriCropPackDataset(Dataset[dict[str, torch.Tensor]]):
    """Lazy per-worker HDF5 dataset with compact hierarchy targets."""

    def __init__(
        self,
        pack_path: Path,
        role: Role,
        *,
        test_fold: int = 0,
        channels: tuple[int, ...] = tuple(range(9)),
        time_stride: int = 2,
        augment: bool = False,
        require_frozen_protocol: bool = True,
    ) -> None:
        import h5py

        self.pack_path = Path(pack_path)
        self.role = role
        self.test_fold = test_fold
        self.channels = tuple(int(channel) for channel in channels)
        self.time_stride = int(time_stride)
        self.augment = bool(augment)
        self._handle: Any | None = None
        self._handle_pid: int | None = None
        if role not in ("train", "validation", "test"):
            raise ValueError("role must be train, validation or test")
        if self.time_stride < 1 or not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("channels must be unique and time_stride positive")
        with h5py.File(self.pack_path, "r", libver="latest", swmr=True) as handle:
            if int(handle.attrs.get("schema_version", -1)) != 1:
                raise ValueError("unsupported ZueriCrop pack schema")
            split_sha = str(handle.attrs.get("split_sha256", ""))
            protocol = str(handle.attrs.get("protocol", ""))
            instance_audit = json.loads(
                str(handle.attrs.get("instance_semantic_boundary_audit", "{}"))
            )
            if (
                require_frozen_protocol
                and protocol == FROZEN_PROTOCOL_NAME
                and split_sha != FROZEN_SPLIT_SHA256
            ):
                raise ValueError("pack is not tied to the frozen crop-dense protocol-v2 split")
            if require_frozen_protocol and protocol not in (
                FROZEN_PROTOCOL_NAME,
                GEO_PURGED_PROTOCOL_NAME,
            ):
                raise ValueError("pack does not use a supported frozen ZueriCrop protocol")
            if require_frozen_protocol and instance_audit.get("status") != "PASS":
                raise ValueError("pack did not pass the hard cross-fold instance audit")
            folds = np.asarray(handle["fold"])
            components = np.asarray(handle["component_id"])
            available_channels = int(handle["data"].shape[-1])
            if min(self.channels) < 0 or max(self.channels) >= available_channels:
                raise ValueError("requested image channel is unavailable")
            self.sample_index = np.asarray(handle["sample_index"], dtype=np.int64)
            hierarchy = handle["hierarchy"]
            self.raw_gt = np.asarray(hierarchy["raw_gt"], dtype=np.int32)
            self.tier_mapping = {
                tier: np.asarray(hierarchy[f"{tier}_index"], dtype=np.int16)
                for tier in ("coarse", "middle", "fine")
            }
            self.class_names = {
                tier: [
                    item.decode("utf-8") if isinstance(item, bytes) else str(item)
                    for item in np.asarray(hierarchy[f"{tier}_names"])
                ]
                for tier in ("coarse", "middle", "fine")
            }
            self.fine_to_middle = np.asarray(hierarchy["fine_to_middle"], dtype=np.int64)
            self.fine_to_coarse = np.asarray(hierarchy["fine_to_coarse"], dtype=np.int64)
            self.support_by_fold = {
                tier: np.asarray(handle["support"][f"{tier}_pixels_by_fold"], dtype=np.int64)
                for tier in ("coarse", "middle", "fine")
            }
        self.isolation_audit = audit_role_isolation(folds, components, test_fold)
        self.indices = fold_roles(folds, test_fold)[role].astype(np.int64)
        self.components = components[self.indices].astype(np.int64)
        self.folds = folds[self.indices].astype(np.int8)

    def __len__(self) -> int:
        return len(self.indices)

    def _file(self) -> Any:
        import h5py

        pid = os.getpid()
        if self._handle is None or self._handle_pid != pid:
            if self._handle is not None:
                self._handle.close()
            self._handle = h5py.File(self.pack_path, "r", libver="latest", swmr=True)
            self._handle_pid = pid
        return self._handle

    def __getitem__(self, position: int) -> dict[str, torch.Tensor]:
        packed_index = int(self.indices[position])
        handle = self._file()
        image = np.asarray(handle["data"][packed_index, :: self.time_stride])
        image = image[..., list(self.channels)]
        image = np.ascontiguousarray(np.transpose(image, (0, 3, 1, 2)), dtype=np.float32)
        image *= 1e-4  # Frozen upstream preprocessing.
        raw = np.asarray(handle["gt"][packed_index, ..., 0])
        instance = np.asarray(handle["gt_instance"][packed_index, ..., 0], dtype=np.int64)
        targets = {
            tier: remap_mask(raw, self.raw_gt, mapping).astype(np.int64)
            for tier, mapping in self.tier_mapping.items()
        }
        image_tensor = torch.from_numpy(image)
        target_tensors = {tier: torch.from_numpy(np.ascontiguousarray(value)) for tier, value in targets.items()}
        instance_tensor = torch.from_numpy(np.ascontiguousarray(instance))
        if self.augment:
            horizontal = bool(torch.rand(()) < 0.5)
            vertical = bool(torch.rand(()) < 0.5)
            dimensions: tuple[int, ...] = tuple(
                dimension for active, dimension in ((horizontal, -1), (vertical, -2)) if active
            )
            if dimensions:
                image_tensor = torch.flip(image_tensor, dimensions)
                target_tensors = {
                    tier: torch.flip(value, dimensions) for tier, value in target_tensors.items()
                }
                instance_tensor = torch.flip(instance_tensor, dimensions)
        return {
            "image": image_tensor,
            "coarse": target_tensors["coarse"],
            "middle": target_tensors["middle"],
            "fine": target_tensors["fine"],
            "instance": instance_tensor,
            "sample_index": torch.tensor(int(self.sample_index[packed_index]), dtype=torch.int64),
            "component_id": torch.tensor(int(self.components[position]), dtype=torch.int64),
            "fold": torch.tensor(int(self.folds[position]), dtype=torch.int8),
        }

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = None
        return state

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._handle_pid = None

    def train_pixel_support(self, tier: str) -> np.ndarray:
        train_folds = sorted(set(range(5)) - {self.test_fold, (self.test_fold + 1) % 5})
        return self.support_by_fold[tier][train_folds].sum(axis=0)


def _seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)


def build_loader(
    dataset: ZueriCropPackDataset,
    *,
    batch_size: int,
    workers: int,
    seed: int,
    shuffle: bool,
) -> DataLoader[dict[str, torch.Tensor]]:
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers non-negative")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        worker_init_fn=_seed_worker,
        generator=generator,
        drop_last=False,
    )


def parse_channels(value: str) -> tuple[int, ...]:
    try:
        channels = tuple(int(item) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise ValueError("channels must be comma-separated integers") from error
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("channels must be a non-empty unique list")
    return channels


def load_pack_metadata(pack_path: Path) -> dict[str, Any]:
    metadata_path = Path(pack_path).parent / "metadata.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))
