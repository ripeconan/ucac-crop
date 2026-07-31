"""Build a density-neutral national SandboxNL development screen pack."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from ptcr.pack_sandboxnl_flevoland import (
    FLOAT_S1_FIELDS,
    TARGET_YEARS,
    YEARS,
    _atomic_json,
    _mapping_table,
    aggregate_orbit_months,
    feature_names,
    git_commit,
    normalize_code,
    one_to_one_mask,
    sha256_file,
    spatial_blocks,
    valid_acquisition_mask,
)

NATIONAL_RELATIVE_ORBITS = (15, 37, 88, 110, 139, 161)
EXCLUDED_PROVINCE = "Flevoland"


def stable_u64(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def density_neutral_indices(
    ids: np.ndarray,
    blocks: np.ndarray,
    sample_size: int,
) -> np.ndarray:
    """Round-robin blocks so dense agricultural regions do not dominate."""

    if sample_size <= 0 or sample_size > len(ids):
        raise ValueError("sample_size must be within the eligible population")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, block in enumerate(blocks.astype(str)):
        grouped[block].append(index)
    for block, indices in grouped.items():
        indices.sort(key=lambda index: stable_u64(f"unit:{int(ids[index])}:{block}"))
    ordered_blocks = sorted(grouped, key=lambda block: stable_u64(f"block:{block}"))
    selected = []
    depth = 0
    while len(selected) < sample_size:
        added = 0
        for block in ordered_blocks:
            rows = grouped[block]
            if depth < len(rows):
                selected.append(rows[depth])
                added += 1
                if len(selected) == sample_size:
                    break
        if not added:
            raise AssertionError("density-neutral sampler exhausted before target size")
        depth += 1
    return np.asarray(selected, dtype=np.int64)


def block_roles(blocks: np.ndarray) -> np.ndarray:
    mapping = {}
    for block in sorted(set(blocks.astype(str).tolist())):
        bucket = stable_u64(f"role:{block}") % 100
        mapping[block] = "train" if bucket < 70 else "selection" if bucket < 85 else "evaluation"
    roles = np.asarray([mapping[str(block)] for block in blocks], dtype="U12")
    for role in ("train", "selection", "evaluation"):
        if int((roles == role).sum()) == 0:
            raise AssertionError(f"national block split has no {role} units")
    return roles


def discover_nc_paths(root: Path, year: int) -> list[Path]:
    paths = sorted(Path(item) for item in glob.glob(str(root / f"{year}_*" / "Prov_*.nc")))
    if len(paths) != 12:
        raise AssertionError(f"expected 12 province NetCDFs for {year}, got {len(paths)}")
    return paths


def build_locator(paths: list[Path]) -> dict[int, tuple[int, int, float, float]]:
    locator: dict[int, tuple[int, int, float, float]] = {}
    for path_index, path in enumerate(paths):
        with h5py.File(path, "r") as handle:
            ids = handle["Parcel_ID/ID"][:].astype(np.int64)
            lon = handle["Parcel_ID/lon"][:].astype(np.float64)
            lat = handle["Parcel_ID/lat"][:].astype(np.float64)
        if len(np.unique(ids)) != len(ids):
            raise AssertionError(f"duplicate IDs inside {path}")
        for row, parcel_id in enumerate(ids):
            key = int(parcel_id)
            if key in locator:
                raise AssertionError(f"annual parcel ID occurs in multiple provinces: {key}")
            locator[key] = (path_index, row, float(lon[row]), float(lat[row]))
    return locator


def outside_province_mask(
    frame: pd.DataFrame,
    paths: dict[int, list[Path]],
    locators: dict[int, dict[int, tuple[int, int, float, float]]],
    province: str,
) -> np.ndarray:
    """Exclude a stable unit if any audited annual parcel belongs to province."""

    excluded_name = f"Prov_{province}.nc"
    outside = np.ones(len(frame), dtype=bool)
    for year in YEARS:
        annual_ids = frame[f"cf{year}"].to_numpy(dtype=np.int64)
        outside &= np.asarray(
            [
                paths[year][locators[year][int(parcel_id)][0]].name != excluded_name
                for parcel_id in annual_ids
            ],
            dtype=bool,
        )
    return outside


def extract_selected_year(
    paths: list[Path],
    locator: dict[int, tuple[int, int, float, float]],
    annual_ids: np.ndarray,
    year: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.full(
        (len(annual_ids), 12, len(feature_names(NATIONAL_RELATIVE_ORBITS))),
        np.nan,
        dtype=np.float32,
    )
    counts = np.zeros((len(annual_ids), 12, len(NATIONAL_RELATIVE_ORBITS)), dtype=np.int16)
    coordinate = np.zeros((len(annual_ids), 2), dtype=np.float64)
    by_path: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for output_index, parcel_id in enumerate(annual_ids):
        path_index, row, lon, lat = locator[int(parcel_id)]
        by_path[path_index].append((row, output_index, int(parcel_id)))
        coordinate[output_index] = (lon, lat)

    for path_index, entries in sorted(by_path.items()):
        entries.sort()
        rows = np.asarray([row for row, _, _ in entries], dtype=np.int64)
        with h5py.File(paths[path_index], "r") as handle:
            time_num = handle["Data/time_num"][rows]
            object_ids = handle["Data/OID"][rows]
            orbits = handle["Data/RO"][rows]
            field_values = {
                field: handle[f"Data/{field}"][rows] for field in FLOAT_S1_FIELDS
            }
        for local, (_, output_index, parcel_id) in enumerate(entries):
            valid = valid_acquisition_mask(time_num[local], object_ids[local], parcel_id)
            values = np.stack(
                [field_values[field][local][valid] for field in FLOAT_S1_FIELDS], axis=1
            ).astype(np.float32)
            features[output_index], counts[output_index] = aggregate_orbit_months(
                time_num[local][valid],
                orbits[local][valid].astype(np.int32),
                values,
                year=year,
                relative_orbits=NATIONAL_RELATIVE_ORBITS,
            )
    return features, counts, coordinate


def run(args: argparse.Namespace) -> dict[str, Any]:
    stack_path = Path(args.stack)
    mapping_path = Path(args.mapping)
    nc_root = Path(args.nc_root)
    annual_archives = {year: Path(getattr(args, f"archive_{year}")) for year in YEARS}
    paths = {year: discover_nc_paths(nc_root, year) for year in YEARS}
    locators = {year: build_locator(paths[year]) for year in YEARS}

    columns = [
        "cropfield",
        "area_ha",
        *(f"cf{year}" for year in YEARS),
        *(f"c{year}" for year in YEARS),
    ]
    frame = pd.read_parquet(stack_path, columns=columns)
    frame = frame.loc[one_to_one_mask(frame)].sort_values("cropfield").reset_index(drop=True)
    available = np.ones(len(frame), dtype=bool)
    for year in YEARS:
        available &= frame[f"cf{year}"].astype(np.int64).isin(locators[year]).to_numpy()
    frame = frame.loc[available].reset_index(drop=True)
    available_before_province_exclusion = len(frame)
    frame = frame.loc[
        outside_province_mask(frame, paths, locators, EXCLUDED_PROVINCE)
    ].reset_index(drop=True)
    excluded_province_units = available_before_province_exclusion - len(frame)
    if excluded_province_units <= 0:
        raise AssertionError(f"no {EXCLUDED_PROVINCE} units were excluded")
    if len(frame) < args.sample_size:
        raise AssertionError(f"only {len(frame)} all-year S1 units available")

    all_coordinate = np.zeros((len(frame), 2), dtype=np.float64)
    for year in YEARS:
        ids = frame[f"cf{year}"].to_numpy(dtype=np.int64)
        all_coordinate += np.asarray(
            [(locators[year][int(parcel_id)][2], locators[year][int(parcel_id)][3]) for parcel_id in ids]
        )
    all_coordinate /= len(YEARS)
    all_blocks = spatial_blocks(all_coordinate[:, 0], all_coordinate[:, 1], args.sample_block_km)
    selected = density_neutral_indices(
        frame["cropfield"].to_numpy(dtype=np.int64), all_blocks, args.sample_size
    )
    frame = frame.iloc[selected].reset_index(drop=True)
    coordinate = all_coordinate[selected]
    blocks = spatial_blocks(coordinate[:, 0], coordinate[:, 1], args.split_block_km)
    roles = block_roles(blocks)

    original_to_hcat = _mapping_table(mapping_path)
    hcat_by_year = {}
    missing_codes: set[str] = set()
    for year in YEARS:
        original = frame[f"c{year}"].map(normalize_code)
        hcat = original.map(original_to_hcat)
        missing_codes.update(original[hcat.isna()].tolist())
        hcat_by_year[year] = hcat.to_numpy(dtype=str)
    if missing_codes:
        raise AssertionError(f"unmapped NL crop codes: {sorted(missing_codes)}")
    hcat_codes = sorted(set(np.concatenate(list(hcat_by_year.values())).tolist()))
    hcat_to_index = {code: index for index, code in enumerate(hcat_codes)}

    target_features = []
    target_counts = []
    target_coordinate = []
    for year in TARGET_YEARS:
        annual_ids = frame[f"cf{year}"].to_numpy(dtype=np.int64)
        features, counts, coords = extract_selected_year(
            paths[year], locators[year], annual_ids, year
        )
        target_features.append(features)
        target_counts.append(counts)
        target_coordinate.append(coords)
    s1 = np.stack(target_features, axis=1)
    acquisition_counts = np.stack(target_counts, axis=1)
    extracted_coordinate = np.mean(np.stack(target_coordinate, axis=1), axis=1)
    coordinate_disagreement = np.linalg.norm(extracted_coordinate - coordinate, axis=1)
    maximum_coordinate_disagreement = float(coordinate_disagreement.max())
    if maximum_coordinate_disagreement > 0.02:
        raise AssertionError(
            "selected locator coordinates are not stable across audited years: "
            f"max={maximum_coordinate_disagreement:.6f} degrees"
        )
    labels = np.stack(
        [[hcat_to_index[value] for value in hcat_by_year[year]] for year in TARGET_YEARS], axis=1
    ).astype(np.int64)
    previous = np.stack(
        [[hcat_to_index[value] for value in hcat_by_year[year - 1]] for year in TARGET_YEARS],
        axis=1,
    ).astype(np.int64)
    if not bool((acquisition_counts.sum(axis=-1) > 0).all()):
        raise AssertionError("national sample contains a parcel-month with no S1 acquisition")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            ids=frame["cropfield"].to_numpy(dtype=np.int64),
            years=np.asarray(TARGET_YEARS, dtype=np.int16),
            annual_parcel_ids=np.stack(
                [frame[f"cf{year}"].to_numpy(dtype=np.int64) for year in TARGET_YEARS], axis=1
            ),
            labels=labels,
            previous_labels=previous,
            s1=s1,
            acquisition_counts=acquisition_counts,
            lon=coordinate[:, 0].astype(np.float32),
            lat=coordinate[:, 1].astype(np.float32),
            blocks=blocks,
            roles=roles,
        )
    os.replace(temporary, output)
    metadata = {
        "schema_version": 1,
        "status": "complete_national_sample_development_not_confirmation",
        "population": (
            "eleven-province globally one-to-one stable units with all-year SandboxNL S1; "
            f"{EXCLUDED_PROVINCE} excluded before sampling"
        ),
        "excluded_province": EXCLUDED_PROVINCE,
        "excluded_province_units": excluded_province_units,
        "eligible_units": len(all_blocks),
        "units": len(frame),
        "samples": len(frame) * len(TARGET_YEARS),
        "target_years": list(TARGET_YEARS),
        "features": feature_names(NATIONAL_RELATIVE_ORBITS),
        "relative_orbits": list(NATIONAL_RELATIVE_ORBITS),
        "classes": len(hcat_codes),
        "hcat4_codes": hcat_codes,
        "sample_rule": "deterministic round-robin over 5 km blocks; label-neutral",
        "sample_block_km": args.sample_block_km,
        "split_rule": "deterministic 70/15/15 hash of stable 10 km spatial blocks",
        "split_block_km": args.split_block_km,
        "role_counts": pd.Series(roles).value_counts().sort_index().to_dict(),
        "role_block_counts": {
            role: len(set(blocks[roles == role].tolist())) for role in ("train", "selection", "evaluation")
        },
        "rotation_rate_by_target_year": {
            str(year): float((labels[:, index] != previous[:, index]).mean())
            for index, year in enumerate(TARGET_YEARS)
        },
        "maximum_annual_coordinate_disagreement_deg": maximum_coordinate_disagreement,
        "acquisitions": {
            "minimum_per_parcel_year": int(acquisition_counts.sum(axis=(2, 3)).min()),
            "median_per_parcel_year": float(np.median(acquisition_counts.sum(axis=(2, 3)))),
            "maximum_per_parcel_year": int(acquisition_counts.sum(axis=(2, 3)).max()),
        },
        "provenance": {
            "stack": str(stack_path),
            "stack_sha256": sha256_file(stack_path),
            "mapping": str(mapping_path),
            "mapping_sha256": sha256_file(mapping_path),
            "annual_archives": {
                str(year): {"path": str(path), "sha256": sha256_file(path)}
                for year, path in annual_archives.items()
            },
            "nc_inputs": {
                str(year): [
                    {"path": str(path), "bytes": path.stat().st_size} for path in paths[year]
                ]
                for year in YEARS
            },
            "code_commit": git_commit(),
            "code_sha256": sha256_file(Path(__file__)),
            "packed_sha256": sha256_file(output),
            "confirmation_data_read": False,
        },
    }
    metadata_path = output.with_suffix(".json")
    _atomic_json(metadata_path, metadata)
    _atomic_json(
        output.with_name("_SUCCESS"),
        {
            "packed_sha256": metadata["provenance"]["packed_sha256"],
            "metadata_sha256": sha256_file(metadata_path),
            "code_commit": metadata["provenance"]["code_commit"],
        },
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--stack", required=True)
    argument_parser.add_argument("--mapping", required=True)
    argument_parser.add_argument("--nc-root", required=True)
    for year in YEARS:
        argument_parser.add_argument(f"--archive-{year}", dest=f"archive_{year}", required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--sample-size", type=int, default=50_000)
    argument_parser.add_argument("--sample-block-km", type=float, default=5.0)
    argument_parser.add_argument("--split-block-km", type=float, default=10.0)
    return argument_parser


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
