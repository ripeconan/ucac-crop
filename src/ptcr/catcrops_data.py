"""Auditable CatCrops 2022-to-2023 protocols over the contiguous data pack."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PADDING_DAY = int(np.iinfo(np.int16).min)
SOURCE_YEAR = 2022
TARGET_YEAR = 2023


@dataclass(frozen=True)
class CatCropsProtocol:
    """Frozen source-year validation and target-year evaluation indices."""

    classes: tuple[int, ...]
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    validation_fraction: float
    seed: int
    target_mode: str
    train_only_source_strata: tuple[tuple[int, int, int], ...]
    split_sha256: str


@dataclass(frozen=True)
class SourceCatCropsProtocol:
    """Source-year-only development split that never indexes target labels."""

    classes: tuple[int, ...]
    train_indices: np.ndarray
    validation_indices: np.ndarray
    validation_fraction: float
    seed: int
    train_only_source_strata: tuple[tuple[int, int, int], ...]
    split_sha256: str


def _load_vector(root: Path, name: str) -> np.ndarray:
    values = np.load(root / f"{name}.npy", mmap_mode="r")
    if values.ndim != 1:
        raise ValueError(f"{name}.npy must be one-dimensional")
    return values


def _stable_order(
    indices: np.ndarray,
    regions: np.ndarray,
    parcel_ids: np.ndarray,
    seed: int,
) -> np.ndarray:
    keys = []
    for index in indices:
        payload = f"{seed}:{int(regions[index])}:{int(parcel_ids[index])}".encode()
        keys.append(hashlib.sha256(payload).digest())
    order = sorted(range(len(indices)), key=keys.__getitem__)
    return indices[np.asarray(order, dtype=np.int64)]


def _source_split(
    source_indices: np.ndarray,
    labels: np.ndarray,
    regions: np.ndarray,
    parcel_ids: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, int, int], ...]]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    train: list[np.ndarray] = []
    validation: list[np.ndarray] = []
    train_only_strata: list[tuple[int, int, int]] = []
    strata = sorted({(int(regions[i]), int(labels[i])) for i in source_indices})
    for region, label in strata:
        selected = source_indices[
            (regions[source_indices] == region) & (labels[source_indices] == label)
        ]
        ordered = _stable_order(selected, regions, parcel_ids, seed)
        if len(ordered) < 2:
            train.append(ordered)
            train_only_strata.append((region, label, len(ordered)))
            continue
        validation_count = round(len(ordered) * validation_fraction)
        validation_count = min(max(validation_count, 1), len(ordered) - 1)
        validation.append(ordered[:validation_count])
        train.append(ordered[validation_count:])
    return (
        np.sort(np.concatenate(train)).astype(np.int64, copy=False),
        np.sort(np.concatenate(validation)).astype(np.int64, copy=False),
        tuple(train_only_strata),
    )


def _split_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        canonical = np.asarray(values, dtype="<i8")
        digest.update(len(canonical).to_bytes(8, "little"))
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def build_catcrops_protocol(
    root: Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
    target_mode: str = "all",
) -> CatCropsProtocol:
    """Build a split without using target-year labels for tuning.

    Validation is a deterministic parcel-level hash split within each
    ``(region, class)`` stratum of 2022.  ``exclude_same_id`` removes 2023
    parcels whose ``(region, parcel_id)`` occurred anywhere in source year.
    """

    if target_mode not in {"all", "exclude_same_id"}:
        raise ValueError(f"unknown target mode: {target_mode}")
    labels = _load_vector(root, "labels")
    years = _load_vector(root, "years")
    regions = _load_vector(root, "regions")
    parcel_ids = _load_vector(root, "parcel_ids")
    lengths = {len(values) for values in (labels, years, regions, parcel_ids)}
    if len(lengths) != 1:
        raise ValueError("CatCrops metadata arrays have inconsistent lengths")

    source_indices = np.flatnonzero(years == SOURCE_YEAR).astype(np.int64)
    test_indices = np.flatnonzero(years == TARGET_YEAR).astype(np.int64)
    if not len(source_indices) or not len(test_indices):
        raise ValueError("CatCrops pack must contain both 2022 and 2023")
    train_indices, validation_indices, train_only_strata = _source_split(
        source_indices,
        labels,
        regions,
        parcel_ids,
        validation_fraction,
        seed,
    )

    if target_mode == "exclude_same_id":
        source_keys = {(int(regions[index]), int(parcel_ids[index])) for index in source_indices}
        test_indices = np.asarray(
            [
                index
                for index in test_indices
                if (int(regions[index]), int(parcel_ids[index])) not in source_keys
            ],
            dtype=np.int64,
        )

    classes = tuple(sorted({int(labels[index]) for index in source_indices}))
    target_classes = {int(labels[index]) for index in test_indices}
    unknown = target_classes - set(classes)
    if unknown:
        raise ValueError(f"target year contains source-unseen CatCrops classes: {sorted(unknown)}")
    digest = _split_digest(train_indices, validation_indices, test_indices)
    return CatCropsProtocol(
        classes=classes,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        validation_fraction=validation_fraction,
        seed=seed,
        target_mode=target_mode,
        train_only_source_strata=train_only_strata,
        split_sha256=digest,
    )


def build_source_catcrops_protocol(
    root: Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> SourceCatCropsProtocol:
    """Build the source split without indexing target-year labels or parcels."""

    labels = _load_vector(root, "labels")
    years = _load_vector(root, "years")
    regions = _load_vector(root, "regions")
    parcel_ids = _load_vector(root, "parcel_ids")
    lengths = {len(values) for values in (labels, years, regions, parcel_ids)}
    if len(lengths) != 1:
        raise ValueError("CatCrops metadata arrays have inconsistent lengths")
    source_indices = np.flatnonzero(years == SOURCE_YEAR).astype(np.int64)
    if not len(source_indices):
        raise ValueError("CatCrops pack contains no source-year rows")
    train_indices, validation_indices, train_only_source_strata = _source_split(
        source_indices,
        labels,
        regions,
        parcel_ids,
        validation_fraction,
        seed,
    )
    classes = tuple(sorted({int(labels[index]) for index in source_indices}))
    return SourceCatCropsProtocol(
        classes=classes,
        train_indices=train_indices,
        validation_indices=validation_indices,
        validation_fraction=validation_fraction,
        seed=seed,
        train_only_source_strata=train_only_source_strata,
        split_sha256=_split_digest(train_indices, validation_indices),
    )


class PackedCatCropsDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Read one frozen CatCrops protocol from memory-mapped contiguous arrays."""

    def __init__(
        self,
        root: Path,
        indices: np.ndarray,
        classes: tuple[int, ...],
        *,
        history: str = "current_year",
        features: str = "s2",
    ) -> None:
        if history not in {"current_year", "two_year"}:
            raise ValueError(f"unknown history protocol: {history}")
        if features not in {"s2", "s2_cp"}:
            raise ValueError(f"unknown feature protocol: {features}")
        self.root = root
        self.indices = np.asarray(indices, dtype=np.int64)
        self.class_to_index = {label: index for index, label in enumerate(classes)}
        self.history = history
        self.channels = 10 if features == "s2" else 11
        self.features = features
        self.data: np.ndarray | None = None
        self.dates: np.ndarray | None = None
        self.lengths: np.ndarray | None = None
        self.labels: np.ndarray | None = None

        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if int(manifest["padding_day"]) != PADDING_DAY:
            raise ValueError("unexpected CatCrops padding value")
        if tuple(manifest["features"][:11]) != (
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B8A",
            "B11",
            "B12",
            "CP",
        ):
            raise ValueError("unexpected CatCrops feature order")

    def _ensure_open(self) -> None:
        if self.data is None:
            self.data = np.load(self.root / "data.npy", mmap_mode="r")
            self.dates = np.load(self.root / "dates.npy", mmap_mode="r")
            self.lengths = np.load(self.root / "lengths.npy", mmap_mode="r")
            self.labels = np.load(self.root / "labels.npy", mmap_mode="r")

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        for name in ("data", "dates", "lengths", "labels"):
            state[name] = None
        return state

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_open()
        assert self.data is not None
        assert self.dates is not None
        assert self.lengths is not None
        assert self.labels is not None
        row = int(self.indices[index])
        length = int(self.lengths[row])
        if length < 1 or length > self.data.shape[1]:
            raise ValueError(f"invalid CatCrops length {length} at row {row}")
        dates = np.asarray(self.dates[row, :length], dtype=np.int64)
        keep = dates != PADDING_DAY
        if self.history == "current_year":
            keep &= dates >= 0
        dates = dates[keep]
        data = np.asarray(self.data[row, :length, : self.channels], dtype=np.float32)[keep]
        raw_label = int(self.labels[row])
        if raw_label not in self.class_to_index:
            raise ValueError(f"CatCrops class {raw_label} is absent from source classes")
        return (
            torch.from_numpy(data.copy()),
            torch.from_numpy(dates.copy()),
            torch.tensor(self.class_to_index[raw_label], dtype=torch.long),
        )


def collate_catcrops_sequences(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad signed-date sequences, retaining an explicit non-calendar sentinel."""

    if not batch:
        raise ValueError("cannot collate an empty batch")
    channels = batch[0][0].shape[1]
    if channels not in {10, 11}:
        raise ValueError(f"unexpected CatCrops channel count: {channels}")
    if any(data.ndim != 2 or data.shape[1] != channels for data, _, _ in batch):
        raise ValueError("inconsistent CatCrops sample shapes")
    max_length = max(1, max(data.shape[0] for data, _, _ in batch))
    data = torch.zeros((len(batch), max_length, channels), dtype=torch.float32)
    dates = torch.full((len(batch), max_length), PADDING_DAY, dtype=torch.long)
    labels = torch.empty(len(batch), dtype=torch.long)
    for position, (sample_data, sample_dates, label) in enumerate(batch):
        length = len(sample_dates)
        data[position, :length] = sample_data
        dates[position, :length] = sample_dates
        labels[position] = label
    return data, dates, labels
