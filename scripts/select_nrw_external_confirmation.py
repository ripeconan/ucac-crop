#!/usr/bin/env python3
"""Freeze a geographically disjoint NRW confirmation subset without model access."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import centroid, from_wkb, get_x, get_y


CELL = 10_000.0
BLOCK = 2_000.0
DEFAULT_SEED_CELL = (29, 565)  # external-v1 frozen value
DEFAULT_CAP = 10_000


def neighbors(cell: tuple[int, int]) -> list[tuple[int, int]]:
    x, y = cell
    return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if dx != 0 or dy != 0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--exclude", required=True, action="append")
    ap.add_argument("--seed-cell", default="29,565")
    ap.add_argument("--cap", type=int, default=DEFAULT_CAP)
    ap.add_argument("--output", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--meta", required=True)
    args = ap.parse_args()
    columns = ["ID", "AREA_HA", "geometry"] + [f"CODE_{year}" for year in range(2019, 2025)]
    frame = pd.read_parquet(args.source, columns=columns)
    eligible = frame["ID"].notna().to_numpy()
    for year in range(2019, 2025):
        eligible &= frame[f"CODE_{year}"].notna().to_numpy()
    area = pd.to_numeric(frame["AREA_HA"], errors="coerce")
    eligible &= area.fillna(0).to_numpy() >= .10
    seed_cell = tuple(int(value) for value in args.seed_cell.split(","))
    if len(seed_cell) != 2:
        raise ValueError("--seed-cell must be gx,gy")
    excluded = set()
    for exclude_path in args.exclude:
        excluded.update(
            pd.read_csv(exclude_path, usecols=["ID"])["ID"].astype(int).tolist())
    eligible &= ~frame["ID"].isin(excluded).to_numpy()
    candidate = frame.loc[eligible].copy().reset_index(drop=True)
    geometry = from_wkb(np.asarray(candidate["geometry"].tolist(), dtype=object))
    centers = centroid(geometry)
    candidate["cx"], candidate["cy"] = get_x(centers), get_y(centers)
    candidate["gx"] = (candidate["cx"] // CELL).astype(np.int64)
    candidate["gy"] = (candidate["cy"] // CELL).astype(np.int64)
    candidate["bx"] = (candidate["cx"] // BLOCK).astype(np.int64)
    candidate["by"] = (candidate["cy"] // BLOCK).astype(np.int64)
    counts = candidate.groupby(["gx", "gy"]).size().to_dict()
    if seed_cell not in counts:
        raise AssertionError(f"Frozen external seed cell missing: {seed_cell}")
    owned, frontier, total = {seed_cell}, [], counts[seed_cell]
    frontier.extend(cell for cell in neighbors(seed_cell) if cell in counts)
    while total < args.cap and frontier:
        best = max(frontier, key=lambda cell: (counts[cell], -cell[0], -cell[1]))
        frontier.remove(best)
        if best in owned:
            continue
        owned.add(best)
        total += counts[best]
        for cell in neighbors(best):
            if cell in counts and cell not in owned and cell not in frontier:
                frontier.append(cell)
    mask = np.asarray([(int(x), int(y)) in owned
                       for x, y in zip(candidate["gx"], candidate["gy"])])
    selected = candidate.loc[mask].copy()
    selected["_hash"] = selected["ID"].astype(int).astype(str).map(
        lambda value: hashlib.sha256(value.encode()).hexdigest())
    selected = selected.sort_values("_hash").head(args.cap).drop(columns="_hash")
    selected = selected.sort_values("ID").reset_index(drop=True)
    active = selected[["ID", "AREA_HA", "cx", "cy", "bx", "by"]].copy()
    labels = selected[["ID", "CODE_2023", "CODE_2024"]].copy()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.labels).parent.mkdir(parents=True, exist_ok=True)
    active.to_csv(args.output, index=False)
    labels.to_csv(args.labels, index=False)
    original = pd.read_csv(args.exclude[0])
    distance = np.sqrt(
        (active["cx"].mean() - original["cx"].mean()) ** 2
        + (active["cy"].mean() - original["cy"].mean()) ** 2)
    ids = active["ID"].astype(int).tolist()
    meta = {
        "schema_version": 1,
        "role": "UNTOUCHED_GEOGRAPHIC_CONFIRMATION_FROZEN_BEFORE_EO_EXTRACTION",
        "selection_rule": "complete 2019-2024 declarations, area>=0.10ha, fixed density-grown cell, hash cap; no class balance or model result",
        "seed_cell_10km": seed_cell,
        "owned_cells_10km": sorted([list(cell) for cell in owned]),
        "n": len(active), "n_blocks_2km": int(active.groupby(["bx", "by"]).ngroups),
        "distance_from_development_centroid_km": float(distance / 1000.0),
        "id_sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
        "active_sha256": sha256(Path(args.output)), "labels_sha256": sha256(Path(args.labels)),
        "source_sha256": sha256(Path(args.source)),
        "excluded_subset_sha256": [sha256(Path(path)) for path in args.exclude],
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
