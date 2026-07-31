"""Build the frozen Flevoland SandboxNL engineering smoke pack.

The pack joins the annual Sentinel-1 parcel rows to stable EuroCrops cropfields,
keeps only three-year one-to-one identities, and aggregates acquisitions into
orbit-aware calendar-month cells.  It is a development smoke artifact, not an
untouched confirmation set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

YEARS = (2017, 2018, 2019)
TARGET_YEARS = (2018, 2019)
RELATIVE_ORBITS = (15, 37, 88, 110, 161)
FLOAT_S1_FIELDS = (
    "vv_mean",
    "vv_std",
    "vh_mean",
    "vh_std",
    "CR_mean",
    "CR_std",
    "lia",
    "pix",
)
FILL_FLOAT_THRESHOLD = 1.0e20


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    frozen = os.environ.get("PTCR_CODE_COMMIT", "").strip().lower()
    if frozen:
        if len(frozen) != 40 or any(ch not in "0123456789abcdef" for ch in frozen):
            raise ValueError("PTCR_CODE_COMMIT must be a full Git SHA")
        return frozen
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def normalize_code(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def one_to_one_mask(frame: pd.DataFrame) -> np.ndarray:
    """Return units whose annual parcel ID is unique in every audited year."""

    complete = np.ones(len(frame), dtype=bool)
    for year in YEARS:
        column = f"cf{year}"
        values = frame[column]
        complete &= values.notna().to_numpy()
        counts = values.value_counts(dropna=True)
        complete &= values.map(counts).eq(1).fillna(False).to_numpy()
        complete &= frame[f"c{year}"].map(normalize_code).ne("").to_numpy()
    return complete


def valid_acquisition_mask(
    time_num: np.ndarray,
    object_ids: np.ndarray,
    parcel_id: int,
) -> np.ndarray:
    return (
        np.isfinite(time_num)
        & (time_num < FILL_FLOAT_THRESHOLD)
        & (object_ids == int(parcel_id))
    )


def hours_since_1900_to_datetime(hours: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime(hours.astype(np.float64), unit="h", origin="1900-01-01")


def feature_names(
    relative_orbits: tuple[int, ...] = RELATIVE_ORBITS,
) -> list[str]:
    names = []
    for orbit in relative_orbits:
        names.extend(f"{field}_r{orbit:03d}" for field in FLOAT_S1_FIELDS)
        names.extend((f"n_acq_r{orbit:03d}", f"present_r{orbit:03d}"))
    return names


def aggregate_orbit_months(
    times: np.ndarray,
    orbits: np.ndarray,
    values: np.ndarray,
    *,
    year: int,
    relative_orbits: tuple[int, ...] = RELATIVE_ORBITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate one parcel-year without pooling distinct relative orbits."""

    if values.ndim != 2 or values.shape[1] != len(FLOAT_S1_FIELDS):
        raise ValueError("values must be [acquisition, FLOAT_S1_FIELDS]")
    if len(times) != len(orbits) or len(times) != len(values):
        raise ValueError("acquisition arrays are not row aligned")
    output = np.full((12, len(feature_names(relative_orbits))), np.nan, dtype=np.float32)
    acquisition_counts = np.zeros((12, len(relative_orbits)), dtype=np.int16)
    if not len(times):
        for orbit_index in range(len(relative_orbits)):
            base = orbit_index * (len(FLOAT_S1_FIELDS) + 2)
            output[:, base + len(FLOAT_S1_FIELDS) :] = 0.0
        return output, acquisition_counts

    dates = hours_since_1900_to_datetime(times)
    if not bool(np.all(dates.year == year)):
        observed = sorted({int(item) for item in dates.year})
        raise AssertionError(f"future/cross-year acquisition detected: expected {year}, got {observed}")
    for orbit_index, orbit in enumerate(relative_orbits):
        base = orbit_index * (len(FLOAT_S1_FIELDS) + 2)
        output[:, base + len(FLOAT_S1_FIELDS) :] = 0.0
        orbit_mask = orbits == orbit
        for month in range(1, 13):
            selected = orbit_mask & (dates.month == month)
            count = int(selected.sum())
            acquisition_counts[month - 1, orbit_index] = count
            if not count:
                continue
            cell = values[selected]
            if not bool(np.isfinite(cell).all() & (cell < FILL_FLOAT_THRESHOLD).all()):
                raise AssertionError("valid acquisitions contain fill or non-finite feature values")
            output[month - 1, base : base + len(FLOAT_S1_FIELDS)] = cell.mean(axis=0)
            output[month - 1, base + len(FLOAT_S1_FIELDS)] = float(count)
            output[month - 1, base + len(FLOAT_S1_FIELDS) + 1] = 1.0
    unknown = sorted({int(item) for item in np.unique(orbits)} - set(relative_orbits))
    if unknown:
        raise AssertionError(f"unexpected relative orbits: {unknown}")
    return output, acquisition_counts


def spatial_blocks(lon: np.ndarray, lat: np.ndarray, size_km: float = 5.0) -> np.ndarray:
    if size_km <= 0:
        raise ValueError("size_km must be positive")
    reference_latitude = float(np.mean(lat))
    x_km = lon * (111.320 * math.cos(math.radians(reference_latitude)))
    y_km = lat * 110.574
    bx = np.floor(x_km / size_km).astype(np.int32)
    by = np.floor(y_km / size_km).astype(np.int32)
    return np.asarray([f"{x}_{y}" for x, y in zip(bx, by, strict=True)], dtype="U24")


def smoke_roles(lat: np.ndarray, size_km: float = 5.0) -> np.ndarray:
    """Density-neutral south/train/north smoke roles with two buffer rows."""

    by = np.floor(lat * 110.574 / size_km).astype(np.int32)
    rows = sorted({int(value) for value in by})
    if len(rows) < 9:
        raise AssertionError(f"too few spatial rows for smoke isolation: {len(rows)}")
    flank = max(2, round(0.2 * len(rows)))
    if 2 * flank + 2 >= len(rows):
        flank = 2
    role_by_row = {row: "selection" for row in rows[:flank]}
    role_by_row[rows[flank]] = "buffer"
    role_by_row.update({row: "train" for row in rows[flank + 1 : -flank - 1]})
    role_by_row[rows[-flank - 1]] = "buffer"
    role_by_row.update({row: "evaluation" for row in rows[-flank:]})
    roles = np.asarray([role_by_row[int(value)] for value in by], dtype="U12")
    if not {"train", "selection", "evaluation", "buffer"}.issubset(set(roles.tolist())):
        raise AssertionError("smoke split did not create every frozen role")
    return roles


def _mapping_table(path: Path) -> dict[str, str]:
    mapping = pd.read_csv(path, dtype=str)
    mapping = mapping[mapping["nuts"].str.lower() == "nl"].copy()
    mapping["original_code"] = mapping["original_code"].map(normalize_code)
    ambiguous = mapping.groupby("original_code")["hcat4_code"].nunique()
    ambiguous = ambiguous[ambiguous > 1]
    if len(ambiguous):
        raise AssertionError(f"ambiguous NL HCAT mapping for {len(ambiguous)} codes")
    mapping = mapping.drop_duplicates("original_code")
    return dict(zip(mapping["original_code"], mapping["hcat4_code"], strict=True))


def _annual_index(path: Path) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        ids = handle["Parcel_ID/ID"][:].astype(np.int64)
        lon = handle["Parcel_ID/lon"][:].astype(np.float64)
        lat = handle["Parcel_ID/lat"][:].astype(np.float64)
    if len(np.unique(ids)) != len(ids):
        raise AssertionError(f"duplicate annual parcel IDs in {path}")
    return {int(value): index for index, value in enumerate(ids)}, lon, lat


def _extract_year(
    path: Path,
    annual_ids: np.ndarray,
    year: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    index, lon_all, lat_all = _annual_index(path)
    rows = np.asarray([index.get(int(value), -1) for value in annual_ids], dtype=np.int64)
    if bool((rows < 0).any()):
        raise AssertionError(f"{int((rows < 0).sum())} joined IDs missing from {path}")
    packed = np.full((len(rows), 12, len(feature_names())), np.nan, dtype=np.float32)
    counts = np.zeros((len(rows), 12, len(RELATIVE_ORBITS)), dtype=np.int16)
    with h5py.File(path, "r") as handle:
        for output_index, (parcel_id, row) in enumerate(zip(annual_ids, rows, strict=True)):
            time_num = handle["Data/time_num"][row]
            object_ids = handle["Data/OID"][row]
            valid = valid_acquisition_mask(time_num, object_ids, int(parcel_id))
            times = time_num[valid]
            orbits = handle["Data/RO"][row][valid].astype(np.int32)
            values = np.stack(
                [handle[f"Data/{field}"][row][valid] for field in FLOAT_S1_FIELDS], axis=1
            ).astype(np.float32)
            packed[output_index], counts[output_index] = aggregate_orbit_months(
                times, orbits, values, year=year
            )
    return packed, counts, lon_all[rows], lat_all[rows]


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    stack_path = Path(args.stack)
    mapping_path = Path(args.mapping)
    annual_paths = {year: Path(getattr(args, f"nc_{year}")) for year in YEARS}
    columns = ["cropfield", "area_ha", *(f"cf{year}" for year in YEARS), *(f"c{year}" for year in YEARS)]
    frame = pd.read_parquet(stack_path, columns=columns)
    frame = frame.loc[one_to_one_mask(frame)].sort_values("cropfield").reset_index(drop=True)

    annual_indices = {year: _annual_index(path)[0] for year, path in annual_paths.items()}
    in_flevoland = np.ones(len(frame), dtype=bool)
    for year in YEARS:
        in_flevoland &= frame[f"cf{year}"].astype(np.int64).isin(annual_indices[year]).to_numpy()
    frame = frame.loc[in_flevoland].reset_index(drop=True)
    if args.expected_units and len(frame) != args.expected_units:
        raise AssertionError(f"expected {args.expected_units} Flevoland units, got {len(frame)}")

    original_to_hcat = _mapping_table(mapping_path)
    hcat_by_year: dict[int, np.ndarray] = {}
    missing_codes: set[str] = set()
    for year in YEARS:
        codes = frame[f"c{year}"].map(normalize_code)
        hcat = codes.map(original_to_hcat)
        missing_codes.update(codes[hcat.isna()].tolist())
        hcat_by_year[year] = hcat.to_numpy(dtype=str)
    if missing_codes:
        raise AssertionError(f"unmapped NL crop codes: {sorted(missing_codes)}")
    hcat_codes = sorted(set(np.concatenate(list(hcat_by_year.values())).tolist()))
    hcat_to_index = {code: index for index, code in enumerate(hcat_codes)}

    target_features = []
    target_counts = []
    coordinates = []
    input_provenance = []
    for year in TARGET_YEARS:
        ids = frame[f"cf{year}"].to_numpy(dtype=np.int64)
        features, counts, lon, lat = _extract_year(annual_paths[year], ids, year)
        target_features.append(features)
        target_counts.append(counts)
        coordinates.append(np.stack([lon, lat], axis=1))
        input_provenance.append(
            {"year": year, "path": str(annual_paths[year]), "sha256": sha256_file(annual_paths[year])}
        )
    s1 = np.stack(target_features, axis=1)
    acquisition_counts = np.stack(target_counts, axis=1)
    coordinate = np.mean(np.stack(coordinates, axis=1), axis=1)
    lon, lat = coordinate[:, 0], coordinate[:, 1]
    blocks = spatial_blocks(lon, lat, args.block_km)
    roles = smoke_roles(lat, args.block_km)
    labels = np.stack(
        [[hcat_to_index[value] for value in hcat_by_year[year]] for year in TARGET_YEARS], axis=1
    ).astype(np.int64)
    previous_labels = np.stack(
        [[hcat_to_index[value] for value in hcat_by_year[year - 1]] for year in TARGET_YEARS],
        axis=1,
    ).astype(np.int64)
    rotations = labels != previous_labels

    if not bool((acquisition_counts.sum(axis=-1) > 0).all()):
        missing = int((acquisition_counts.sum(axis=-1) == 0).sum())
        raise AssertionError(f"{missing} parcel-months have no S1 acquisitions")
    present_indices = [
        orbit_index * (len(FLOAT_S1_FIELDS) + 2) + len(FLOAT_S1_FIELDS) + 1
        for orbit_index in range(len(RELATIVE_ORBITS))
    ]
    if not np.array_equal(s1[..., present_indices] > 0, acquisition_counts > 0):
        raise AssertionError("presence channels disagree with acquisition counts")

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
            previous_labels=previous_labels,
            s1=s1,
            acquisition_counts=acquisition_counts,
            lon=lon.astype(np.float32),
            lat=lat.astype(np.float32),
            blocks=blocks,
            roles=roles,
        )
    os.replace(temporary, output)

    role_counts = pd.Series(roles).value_counts().sort_index().to_dict()
    metadata = {
        "schema_version": 1,
        "status": "complete_engineering_smoke_not_confirmation",
        "population": "Flevoland strict three-year one-to-one stable cropfields",
        "units": len(frame),
        "target_years": list(TARGET_YEARS),
        "samples": int(len(frame) * len(TARGET_YEARS)),
        "features": feature_names(),
        "relative_orbits": list(RELATIVE_ORBITS),
        "aggregation": "within-calendar-month mean, separate channel group per relative orbit",
        "cutoff_rule": "month t contains only acquisitions timestamped inside month t; GRU prefixes are cumulative months <=t",
        "classes": len(hcat_codes),
        "hcat4_codes": hcat_codes,
        "role_counts": role_counts,
        "block_km": args.block_km,
        "spatial_blocks": len(set(blocks.tolist())),
        "rotation_rate_by_target_year": {
            str(year): float(rotations[:, index].mean())
            for index, year in enumerate(TARGET_YEARS)
        },
        "acquisitions": {
            "minimum_per_parcel_year": int(acquisition_counts.sum(axis=(2, 3)).min()),
            "median_per_parcel_year": float(np.median(acquisition_counts.sum(axis=(2, 3)))),
            "maximum_per_parcel_year": int(acquisition_counts.sum(axis=(2, 3)).max()),
            "missing_parcel_months": int((acquisition_counts.sum(axis=-1) == 0).sum()),
        },
        "provenance": {
            "stack": str(stack_path),
            "stack_sha256": sha256_file(stack_path),
            "mapping": str(mapping_path),
            "mapping_sha256": sha256_file(mapping_path),
            "annual_inputs": input_provenance,
            "code_commit": git_commit(),
            "code_sha256": sha256_file(Path(__file__)),
            "packed_sha256": sha256_file(output),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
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
    for year in YEARS:
        argument_parser.add_argument(f"--nc-{year}", dest=f"nc_{year}", required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--expected-units", type=int, default=3165)
    argument_parser.add_argument("--block-km", type=float, default=5.0)
    return argument_parser


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
