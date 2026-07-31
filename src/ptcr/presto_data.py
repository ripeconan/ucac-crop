"""Monthly EuroCropsML adapter for the pretrained Presto encoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ptcr.packed_data import PackedEuroCropsDataset

MONTH_ENDS = np.array((30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 365))
S2_SOURCE_INDICES = np.array((1, 2, 3, 4, 5, 6, 7, 8, 11, 12))
PRESTO_S2_INDICES = np.arange(2, 12)
PRESTO_NDVI_INDEX = 16


def to_presto_monthly(
    observations: np.ndarray, dates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert an irregular 13-band S2 series to Presto's 12x17 input.

    For months with several observations, the lowest B4 reflectance is used.
    This is equivalent to EuroCropsML's public monthly cloud heuristic up to
    ties because its estimated cloud probability is monotone in B4.
    """
    if observations.ndim != 2 or observations.shape[1] != 13:
        raise ValueError("observations must have shape [time, 13]")
    if dates.shape != (len(observations),):
        raise ValueError("dates must have one day-of-year value per observation")
    inputs = np.zeros((12, 17), dtype=np.float32)
    mask = np.ones((12, 17), dtype=bool)
    months = np.searchsorted(MONTH_ENDS, dates, side="left").clip(0, 11)
    for month in np.unique(months):
        candidates = np.flatnonzero(months == month)
        selected = candidates[np.argmin(observations[candidates, 3])]
        s2 = observations[selected, S2_SOURCE_INDICES]
        inputs[month, PRESTO_S2_INDICES] = s2
        mask[month, PRESTO_S2_INDICES] = False
        red = observations[selected, 3]
        nir = observations[selected, 7]
        inputs[month, PRESTO_NDVI_INDEX] = (nir - red) / max(nir + red, 1e-6)
        mask[month, PRESTO_NDVI_INDEX] = False
    return inputs, mask


class PackedPrestoDataset(Dataset[tuple[torch.Tensor, ...]]):
    """Read the packed rows and expose normalized monthly Presto tensors."""

    def __init__(
        self,
        root: Path,
        filenames: list[str],
        classes: tuple[str, ...],
        cache_root: Path | None = None,
    ) -> None:
        self.base = PackedEuroCropsDataset(
            root, filenames, classes, remove_band_indices=()
        )
        self.root = root
        self.cache_root = cache_root
        self.centers: np.ndarray | None = None
        self.cached_inputs: np.ndarray | None = None
        self.cached_mask: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.base)

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["centers"] = None
        state["cached_inputs"] = None
        state["cached_mask"] = None
        return state

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        if self.centers is None:
            self.centers = np.load(self.root / "centers.npy", mmap_mode="r")
        row, _ = self.base.records[index]
        label = torch.tensor(self.base.records[index][1])
        if self.cache_root is not None:
            if self.cached_inputs is None:
                self.cached_inputs = np.load(self.cache_root / "inputs.npy", mmap_mode="r")
                self.cached_mask = np.load(self.cache_root / "mask.npy", mmap_mode="r")
            assert self.cached_mask is not None
            inputs = np.asarray(self.cached_inputs[row], dtype=np.float32).copy()
            mask = np.asarray(self.cached_mask[row], dtype=bool).copy()
        else:
            observations, dates, label = self.base[index]
            inputs, mask = to_presto_monthly(observations.numpy(), dates.numpy())
        # Packed centers are (longitude, latitude); Presto expects (latitude, longitude).
        center = np.asarray(self.centers[row], dtype=np.float32)[::-1].copy()
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(mask),
            torch.from_numpy(center),
            label,
        )
