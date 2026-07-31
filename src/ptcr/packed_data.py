"""Data access for the contiguous EuroCropsML Stage 0 representation."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ptcr.hcat import parse_parcel_filename


def load_split(path: Path) -> dict[str, list[str]]:
    """Load list-valued partitions from an official split JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {key: value for key, value in payload.items() if isinstance(value, list)}


def classes_in(filenames: Iterable[str]) -> set[str]:
    return {parse_parcel_filename(filename).hcat for filename in filenames}


@dataclass(frozen=True)
class Scenario:
    name: str
    train_files: list[str]
    validation_files: list[str]
    test_files: list[str]
    classes: tuple[str, ...]
    open_target: bool


def build_scenario(name: str, source_split: Path, target_split: Path) -> Scenario:
    """Build a closed-set transfer or within-target Stage 0 scenario."""
    source = load_split(source_split)
    target = load_split(target_split)
    if name == "closed79":
        source_all = [filename for values in source.values() for filename in values]
        target_all = [filename for values in target.values() for filename in values]
        shared = classes_in(source_all) & classes_in(target_all)

        def keep_shared(filenames: list[str]) -> list[str]:
            return [
                filename
                for filename in filenames
                if parse_parcel_filename(filename).hcat in shared
            ]

        return Scenario(
            name=name,
            train_files=keep_shared(source["train"]),
            validation_files=keep_shared(source["val"]),
            test_files=keep_shared(target["test"]),
            classes=tuple(sorted(shared)),
            open_target=False,
        )
    if name == "ee_full":
        classes = classes_in(
            target["train"] + target["val"] + target["test"]
        )
        return Scenario(
            name=name,
            train_files=target["train"],
            validation_files=target["val"],
            test_files=target["test"],
            classes=tuple(sorted(classes)),
            open_target=False,
        )
    if name == "open_source":
        source_all = [filename for values in source.values() for filename in values]
        return Scenario(
            name=name,
            train_files=source["train"],
            validation_files=source["val"],
            test_files=target["test"],
            classes=tuple(sorted(classes_in(source_all))),
            open_target=True,
        )
    raise ValueError(f"Unknown scenario: {name}")


def _row_index(manifest: Path) -> dict[str, int]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        return {row["filename"]: int(row["row"]) for row in csv.DictReader(handle)}


class PackedEuroCropsDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Read selected rows from the normalized contiguous Stage 0 arrays."""

    def __init__(
        self,
        root: Path,
        filenames: list[str],
        classes: tuple[str, ...],
        remove_band_indices: tuple[int, ...] = (10,),
        allow_unknown: bool = False,
    ) -> None:
        self.root = root
        index = _row_index(root / "manifest.csv")
        class_to_index = {code: position for position, code in enumerate(classes)}
        self.records: list[tuple[int, int]] = []
        missing: list[str] = []
        for filename in filenames:
            row = index.get(filename)
            if row is None:
                missing.append(filename)
                continue
            code = parse_parcel_filename(filename).hcat
            if code not in class_to_index and not allow_unknown:
                continue
            self.records.append((row, class_to_index.get(code, -1)))
        if missing:
            raise FileNotFoundError(
                f"Packed dataset is missing {len(missing)} files: {missing[:5]}"
            )
        self.keep_bands = np.array(
            [index for index in range(13) if index not in remove_band_indices], dtype=np.int64
        )
        # Open memory maps lazily inside each DataLoader process. Inheriting a
        # multi-gigabyte mmap through both DDP and forked workers is not stable
        # on every Linux/filesystem combination.
        self.data: np.ndarray | None = None
        self.dates: np.ndarray | None = None
        self.lengths: np.ndarray | None = None

    def _ensure_open(self) -> None:
        if self.data is None:
            self.data = np.load(self.root / "data.npy", mmap_mode="r")
            self.dates = np.load(self.root / "dates.npy", mmap_mode="r")
            self.lengths = np.load(self.root / "lengths.npy", mmap_mode="r")

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["data"] = None
        state["dates"] = None
        state["lengths"] = None
        return state

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_open()
        assert self.data is not None and self.dates is not None and self.lengths is not None
        row, label = self.records[index]
        length = int(self.lengths[row])
        if length < 1 or length > self.data.shape[1]:
            raise ValueError(f"Invalid packed length {length} at row {row}")
        # Apply the band selection after slicing the row so NumPy does not move
        # the advanced-indexed band dimension in front of the time dimension.
        data = np.asarray(self.data[row, :length][:, self.keep_bands], dtype=np.float32)
        dates = np.asarray(self.dates[row, :length], dtype=np.int64)
        return torch.from_numpy(data.copy()), torch.from_numpy(dates.copy()), torch.tensor(label)


def collate_variable_sequences(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad only to the largest observation count in the current batch."""
    max_length = max(data.shape[0] for data, _, _ in batch)
    channels = batch[0][0].shape[1]
    shapes = [tuple(sample_data.shape) for sample_data, _, _ in batch]
    if max_length > 366 or channels != 12 or any(len(shape) != 2 for shape in shapes):
        raise ValueError(f"Invalid batch sample shapes: {shapes}")
    data = torch.zeros((len(batch), max_length, channels), dtype=torch.float32)
    dates = torch.full((len(batch), max_length), -1, dtype=torch.long)
    labels = torch.empty(len(batch), dtype=torch.long)
    for index, (sample_data, sample_dates, label) in enumerate(batch):
        length = sample_data.shape[0]
        data[index, :length] = sample_data
        dates[index, :length] = sample_dates
        labels[index] = label
    return data, dates, labels
