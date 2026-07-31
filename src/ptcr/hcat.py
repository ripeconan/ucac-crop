"""Utilities for the ten-digit HCAT3 crop codes used by EuroCropsML."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FILENAME_RE = re.compile(
    r"^(?P<nuts3>[A-Z]{2}[A-Z0-9]{3})_(?P<parcel>.+)_(?P<hcat>\d{10})\.npz$"
)


def normalize_hcat(code: str | int) -> str:
    """Return a validated, zero-preserving ten-digit HCAT code."""
    value = str(code).strip()
    if not value.isdigit() or len(value) != 10:
        raise ValueError(f"HCAT code must contain exactly ten digits: {code!r}")
    return value


def hcat_path(code: str | int) -> tuple[str, ...]:
    """Return distinct encoded ancestors from coarsest to the labelled node.

    HCAT3 stores five two-digit decisions in a ten-digit code.  Missing deeper
    decisions are encoded as ``00``.  A synthetic dataset root is deliberately
    not included here; callers can prepend it when constructing a full tree.
    """
    value = normalize_hcat(code)
    pairs = [value[index : index + 2] for index in range(0, 10, 2)]
    path: list[str] = []
    for depth in range(1, len(pairs) + 1):
        node = "".join(pairs[:depth] + ["00"] * (len(pairs) - depth))
        if not path or path[-1] != node:
            path.append(node)
        if all(pair == "00" for pair in pairs[depth:]):
            break
    return tuple(path)


@dataclass(frozen=True)
class ParcelKey:
    """Metadata encoded in a preprocessed EuroCropsML filename."""

    filename: str
    nuts3: str
    country: str
    parcel: str
    hcat: str

    @property
    def path(self) -> tuple[str, ...]:
        return hcat_path(self.hcat)


def parse_parcel_filename(filename: str) -> ParcelKey:
    """Parse ``<NUTS3>_<parcel>_<HCAT>.npz`` into typed metadata."""
    basename = filename.rsplit("/", maxsplit=1)[-1]
    match = _FILENAME_RE.fullmatch(basename)
    if match is None:
        raise ValueError(f"Unexpected EuroCropsML filename: {filename!r}")
    nuts3 = match.group("nuts3")
    return ParcelKey(
        filename=basename,
        nuts3=nuts3,
        country=nuts3[:2],
        parcel=match.group("parcel"),
        hcat=match.group("hcat"),
    )
