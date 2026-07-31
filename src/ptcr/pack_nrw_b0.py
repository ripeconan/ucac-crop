#!/usr/bin/env python3
"""Pack audited NRW EO tables into causal 12-cutoff compact-GRU tensors."""
from __future__ import annotations

import argparse
import calendar
import glob
import hashlib
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .nrw_b0_utils import S2_BANDS, grid_dates, sha256_file

YEARS = (2020, 2021, 2022)
S1_RELATIVE_ORBITS = (15, 117, 66, 139)


def month_cutoff_dates(year: int) -> list[str]:
    grid = grid_dates(year, 6)
    selected = []
    for month in range(1, 13):
        end = date(year, month, calendar.monthrange(year, month)[1])
        selected.append(max(item for item in grid if item <= end).isoformat())
    return selected


def frozen_roles(subset: pd.DataFrame) -> np.ndarray:
    rows = sorted(int(value) for value in subset["by"].unique())
    if len(rows) != 15:
        raise AssertionError(f"Expected 15 north-south block rows, got {rows}")
    role_by_row = {value: "selection" for value in rows[:3]}
    role_by_row[rows[3]] = "buffer"
    role_by_row.update({value: "train" for value in rows[4:11]})
    role_by_row[rows[11]] = "buffer"
    role_by_row.update({value: "evaluation" for value in rows[12:]})
    return subset["by"].map(role_by_row).to_numpy(dtype="U10")


def frozen_class_map(subset: pd.DataFrame, roles: np.ndarray, tree: dict,
                     minimum_support: int = 20) -> dict:
    code_to_group = {int(row["code"]): row["group"] for row in tree["leaves"]}
    target_columns = [f"CODE_{year}" for year in YEARS]
    all_label_columns = ["CODE_2019"] + target_columns
    train = subset.loc[roles == "train", target_columns]
    observed = sorted({int(value) for column in all_label_columns
                       for value in subset[column].dropna().tolist()})
    support = {code: int((train == code).sum().sum()) for code in observed}
    token_for_code = {}
    for code in observed:
        group = code_to_group.get(code, "LEGACY_OTHER")
        token_for_code[code] = (f"CODE_{code}" if support[code] >= minimum_support
                                else f"OTHER_{group}")
    tokens = sorted(set(token_for_code.values()))
    token_to_index = {token: idx for idx, token in enumerate(tokens)}
    return {
        "minimum_train_field_year_support": minimum_support,
        "tokens": tokens,
        "token_to_index": token_to_index,
        "code_to_index": {str(code): token_to_index[token]
                          for code, token in token_for_code.items()},
        "train_support": {str(code): support[code] for code in observed},
    }


def _assign_rows(array: np.ndarray, frame: pd.DataFrame, id_to_index: dict[int, int],
                 year_index: int, cutoff_to_month: dict[str, int], columns: list[str],
                 feature_indices: list[int]) -> int:
    frame = frame[frame["cutoff"].isin(cutoff_to_month)].copy()
    if frame.empty:
        return 0
    frame["parcel_index"] = frame["pid"].map(id_to_index)
    frame = frame.dropna(subset=["parcel_index"])
    parcel_index = frame["parcel_index"].to_numpy(dtype=np.int64)
    month_index = frame["cutoff"].map(cutoff_to_month).to_numpy(dtype=np.int64)
    values = frame[columns].to_numpy(dtype=np.float32)
    for source_col, feature_index in enumerate(feature_indices):
        array[parcel_index, year_index, month_index, feature_index] = values[:, source_col]
    return len(frame)


def _load_s2(array: np.ndarray, paths: list[Path], kind: str,
             id_to_index: dict[int, int]) -> list[dict]:
    provenance = []
    columns = ["pid", "kind", "area_m2", "year", "cutoff"] + S2_BANDS
    for path in paths:
        frame = pd.read_parquet(path, columns=columns)
        frame = frame[frame["kind"] == kind]
        if kind == "core":
            frame = frame[frame["area_m2"] >= 400.0]
        years = sorted(int(item) for item in frame["year"].dropna().unique())
        if len(years) != 1:
            raise AssertionError(f"Expected one year in {path}, got {years}")
        year = years[0]
        cutoff_to_month = {value: idx for idx, value in enumerate(month_cutoff_dates(year))}
        rows = _assign_rows(array, frame, id_to_index, YEARS.index(year), cutoff_to_month,
                            S2_BANDS, list(range(10)))
        # S2 presence is a causal observed-value mask, never an audit-time feature.
        present = frame[["pid", "cutoff", "B2"]].copy()
        present["present"] = present["B2"].notna().astype(np.float32)
        _assign_rows(array, present, id_to_index, YEARS.index(year), cutoff_to_month,
                     ["present"], [10])
        provenance.append({"path": str(path), "sha256": sha256_file(path), "rows_used": rows})
    return provenance


def _load_s1(array: np.ndarray, paths: list[Path], kind: str,
             id_to_index: dict[int, int]) -> list[dict]:
    provenance = []
    columns = ["pid", "kind", "area_m2", "year", "cutoff", "relative_orbit", "VV", "VH"]
    for path in paths:
        frame = pd.read_parquet(path, columns=columns)
        frame = frame[frame["kind"] == kind]
        if kind == "core":
            frame = frame[frame["area_m2"] >= 400.0]
        years = sorted(int(item) for item in frame["year"].dropna().unique())
        relative = sorted(int(item) for item in frame["relative_orbit"].dropna().unique())
        if len(years) != 1 or len(relative) != 1 or relative[0] not in S1_RELATIVE_ORBITS:
            raise AssertionError(f"Bad S1 channel identity in {path}: years={years} relative={relative}")
        year, relative_orbit = years[0], relative[0]
        channel = S1_RELATIVE_ORBITS.index(relative_orbit)
        cutoff_to_month = {value: idx for idx, value in enumerate(month_cutoff_dates(year))}
        rows = _assign_rows(array, frame, id_to_index, YEARS.index(year), cutoff_to_month,
                            ["VV", "VH"], [2 * channel, 2 * channel + 1])
        present = frame[["pid", "cutoff", "VV"]].copy()
        present["present"] = present["VV"].notna().astype(np.float32)
        _assign_rows(array, present, id_to_index, YEARS.index(year), cutoff_to_month,
                     ["present"], [8 + channel])
        provenance.append({"path": str(path), "sha256": sha256_file(path), "rows_used": rows,
                           "year": year, "relative_orbit": relative_orbit})
    return provenance


def _paths(patterns: list[str]) -> list[Path]:
    found = []
    for pattern in patterns:
        found.extend(Path(item) for item in glob.glob(pattern))
    unique = sorted(set(path.resolve() for path in found))
    if not unique:
        raise FileNotFoundError(f"No input files matched: {patterns}")
    return unique


def pack(args) -> None:
    subset = pd.read_csv(args.subset).sort_values("ID").reset_index(drop=True)
    roles_all = frozen_roles(subset)
    tree = json.loads(Path(args.tree).read_text(encoding="utf-8"))
    class_map = frozen_class_map(subset, roles_all, tree, args.minimum_support)
    if args.kind == "core":
        canary = pd.read_parquet(args.s2_2022, columns=["pid", "kind", "area_m2"])
        eligible = sorted(int(value) for value in canary.loc[
            (canary.kind == "core") & (canary.area_m2 >= 400.0), "pid"].unique())
        if len(eligible) != 8358:
            raise AssertionError(f"Frozen core set expected 8358 IDs, got {len(eligible)}")
        subset = subset[subset["ID"].isin(eligible)].reset_index(drop=True)
        roles = frozen_roles(subset)
    else:
        roles = roles_all
    ids = subset["ID"].to_numpy(dtype=np.int64)
    id_to_index = {int(pid): idx for idx, pid in enumerate(ids)}
    s2 = np.full((len(ids), len(YEARS), 12, 11), np.nan, dtype=np.float32)
    s2[..., 10] = 0.0
    s1 = np.full((len(ids), len(YEARS), 12, 12), np.nan, dtype=np.float32)
    s1[..., 8:] = 0.0
    s2_paths = _paths(args.s2_patterns) + [Path(args.s2_2022).resolve()]
    s1_paths = _paths(args.s1_patterns)
    s2_provenance = _load_s2(s2, s2_paths, args.kind, id_to_index)
    s1_provenance = _load_s1(s1, s1_paths, args.kind, id_to_index)
    expected_s1_channels = {(year, orbit) for year in YEARS for orbit in S1_RELATIVE_ORBITS}
    channel_pairs = {(int(item["year"]), int(item["relative_orbit"]))
                     for item in s1_provenance}
    if channel_pairs != expected_s1_channels:
        raise AssertionError(f"S1 channels incomplete: missing={expected_s1_channels-channel_pairs}")
    code_to_index = {int(key): int(value) for key, value in class_map["code_to_index"].items()}
    labels = np.stack([
        subset[f"CODE_{year}"].map(code_to_index).to_numpy(dtype=np.int64) for year in YEARS
    ], axis=1)
    previous = np.stack([
        subset[f"CODE_{year-1}"].map(code_to_index).to_numpy(dtype=np.int64) for year in YEARS
    ], axis=1)
    if np.isnan(s2[..., :10]).all(axis=-1).any():
        # Missing windows are legal, but the explicit presence channel must agree.
        missing = np.isnan(s2[..., :10]).all(axis=-1)
        if not np.array_equal(missing, s2[..., 10] == 0):
            raise AssertionError("S2 missing mask does not match spectral availability")
    block = np.array([f"{bx}_{by}" for bx, by in zip(subset.bx, subset.by)], dtype="U16")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, ids=ids, years=np.array(YEARS), roles=roles, blocks=block,
                            labels=labels, previous_labels=previous, s2=s2, s1=s1)
    os.replace(tmp, output)
    metadata = {
        "schema_version": 1, "kind": args.kind, "rows": len(ids),
        "years": YEARS, "month_cutoffs": {str(year): month_cutoff_dates(year) for year in YEARS},
        "s2_features": S2_BANDS + ["S2_present"],
        "s1_features": [f"{band}_r{orbit:03d}" for orbit in S1_RELATIVE_ORBITS for band in ("VV", "VH")]
                       + [f"S1_present_r{orbit:03d}" for orbit in S1_RELATIVE_ORBITS],
        "partition_counts": pd.Series(roles).value_counts().sort_index().to_dict(),
        "class_map": class_map, "tree_sha256": sha256_file(args.tree),
        "subset_sha256": sha256_file(args.subset), "packed_sha256": sha256_file(output),
        "s2_inputs": s2_provenance, "s1_inputs": s1_provenance,
    }
    meta_path = output.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(output), "sha256": metadata["packed_sha256"],
                      "kind": args.kind, "rows": len(ids),
                      "classes": len(class_map["tokens"]),
                      "partitions": metadata["partition_counts"]}, indent=2))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="data_sources/nrw_b0_subset_v2.csv")
    ap.add_argument("--tree", default="data_sources/nrw_field/codebook/nrw_b0_official_tree.json")
    ap.add_argument("--kind", choices=["full", "core"], required=True)
    ap.add_argument("--s2-patterns", nargs="+", default=[
        "data_sources/nrw_field/downloads/nrw_async_full_s2_long/*.parquet"])
    ap.add_argument("--s2-2022", default="data_sources/nrw_field/downloads/nrw_b0_S2_2022.parquet")
    ap.add_argument("--s1-patterns", nargs="+", default=[
        "data_sources/nrw_field/downloads/nrw_async_full_s1_long/*.parquet"])
    ap.add_argument("--minimum-support", type=int, default=20)
    ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    pack(parser().parse_args())


if __name__ == "__main__":
    main()
