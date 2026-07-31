"""Aligned, source-auditable CatCrops ancillary context.

The contiguous CatCrops pack deliberately contains only Sentinel-2 observations
and parcel identifiers.  The public release also provides previous-crop,
irrigation, elevation, and slope fields.  This module packs those fields in the
*same row order* as the contiguous observations and exposes a dataset that keeps
the temporal and static modalities separate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptcr.catcrops_data import PackedCatCropsDataset, collate_catcrops_sequences
from ptcr.pack_catcrops import PARTITIONS

CONTEXT_COLUMNS = (
    "previous_class",  # 0=unknown, otherwise source class index + 1
    "irrigation",  # 0=unknown, otherwise public irrigation code + 1
    "elevation_m",
    "slope_degrees",
    "region",  # 1=baixter, 2=lleida
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _optional_number(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _class_mapping(path: Path) -> dict[int, int]:
    rows = _read_rows(path)
    mapping: dict[int, int] = {}
    for row in rows:
        mapping[int(float(row["code"]))] = int(float(row["id"]))
    if not mapping:
        raise ValueError("empty CatCrops class mapping")
    return mapping


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_catcrops_context(
    packed_root: Path,
    raw_root: Path,
    output: Path,
    *,
    include_target_context: bool = False,
) -> dict[str, Any]:
    """Pack public ancillary fields after verifying parcel-by-parcel alignment."""

    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing context pack: {output}")
    manifest = json.loads((packed_root / "manifest.json").read_text(encoding="utf-8"))
    parcel_ids = np.load(packed_root / "parcel_ids.npy", mmap_mode="r")
    years = np.load(packed_root / "years.npy", mmap_mode="r")
    regions = np.load(packed_root / "regions.npy", mmap_mode="r")
    class_mapping = _class_mapping(raw_root / "classmapping.csv")
    context = np.empty((len(parcel_ids), len(CONTEXT_COLUMNS)), dtype=np.float32)

    offset = 0
    previous_known = 0
    for year, region_name in PARTITIONS:
        expected = manifest["partitions"][f"{year}_{region_name}"]
        if year != 2022 and not include_target_context:
            stop = int(expected["stop"])
            region_value = int(region_name == "lleida")
            context[offset:stop] = (0, 0, 0.0, 0.0, region_value + 1)
            offset = stop
            continue
        rows = _read_rows(raw_root / str(year) / "L2A" / f"{region_name}.csv")
        if len(rows) != int(expected["samples"]) or offset != int(expected["start"]):
            raise ValueError(f"partition layout differs for {year}_{region_name}")
        region_value = int(region_name == "lleida")
        for row in rows:
            parcel_id = int(row["id"])
            if (
                parcel_id != int(parcel_ids[offset])
                or int(years[offset]) != year
                or int(regions[offset]) != region_value
            ):
                raise ValueError(f"context alignment failed at packed row {offset}")
            previous_crop = _optional_number(row.get("pcrop_code"))
            previous_class = 0
            if previous_crop is not None:
                mapped = class_mapping.get(int(previous_crop))
                if mapped is not None:
                    previous_class = mapped + 1
                    previous_known += 1
            irrigation = _optional_number(row.get("sreg_code"))
            elevation = _optional_number(row.get("elev"))
            slope = _optional_number(row.get("slope"))
            context[offset] = (
                previous_class,
                0 if irrigation is None else int(irrigation) + 1,
                0.0 if elevation is None else elevation,
                0.0 if slope is None else slope,
                region_value + 1,
            )
            offset += 1
    if offset != len(parcel_ids):
        raise ValueError("context pack did not consume every packed row")

    output.mkdir(parents=True)
    np.save(output / "context.npy", context)
    result = {
        "schema_version": 1,
        "packed_root": str(packed_root),
        "raw_root": str(raw_root),
        "samples": len(context),
        "columns": CONTEXT_COLUMNS,
        "previous_class_encoding": "0 unknown; otherwise contiguous CatCrops class index + 1",
        "irrigation_encoding": "0 unknown; otherwise public sreg_code + 1",
        "region_encoding": {"1": "baixter", "2": "lleida"},
        "previous_class_known_fraction": previous_known / len(context),
        "target_context_available": include_target_context,
        "target_metadata_read": include_target_context,
        "target_labels_used": False,
        "context_sha256": _sha256(output / "context.npy"),
        "packed_manifest_sha256": _sha256(packed_root / "manifest.json"),
    }
    (output / "manifest.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return result


class PackedCatCropsContextDataset(torch.utils.data.Dataset):
    """Pair the frozen temporal sample with separately encoded static context."""

    def __init__(
        self,
        packed_root: Path,
        context_root: Path,
        indices: np.ndarray,
        classes: tuple[int, ...],
        *,
        history: str,
        features: str,
    ) -> None:
        self.temporal = PackedCatCropsDataset(
            packed_root, indices, classes, history=history, features=features
        )
        self.indices = np.asarray(indices, dtype=np.int64)
        self.context_path = context_root / "context.npy"
        context = np.load(self.context_path, mmap_mode="r")
        if context.shape != (len(np.load(packed_root / "labels.npy", mmap_mode="r")), 5):
            raise ValueError("context pack shape differs from CatCrops pack")
        self.context: np.ndarray | None = context
        context_manifest = json.loads(
            (context_root / "manifest.json").read_text(encoding="utf-8")
        )
        if tuple(context_manifest["columns"]) != CONTEXT_COLUMNS:
            raise ValueError("unexpected CatCrops context column order")
        if bool(context_manifest.get("target_labels_used", True)):
            raise ValueError("context pack provenance indicates target-label use")

    def __len__(self) -> int:
        return len(self.indices)

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["context"] = None
        return state

    def _ensure_context(self) -> None:
        if self.context is None:
            self.context = np.load(self.context_path, mmap_mode="r")

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # DataLoader workers unpickle datasets.  Keep the explicit path rather
        # than relying on NumPy memmap pickling behavior.
        self._ensure_context()
        assert self.context is not None
        data, dates, label = self.temporal[index]
        row = int(self.indices[index])
        values = np.asarray(self.context[row], dtype=np.float32)
        return data, dates, label, torch.from_numpy(values.copy())


def collate_catcrops_context(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    temporal = [(data, dates, label) for data, dates, label, _ in batch]
    data, dates, labels = collate_catcrops_sequences(temporal)
    context = torch.stack([values for _, _, _, values in batch])
    return data, dates, labels, context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-target-context", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            pack_catcrops_context(
                args.packed_root,
                args.raw_root,
                args.output,
                include_target_context=args.include_target_context,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
