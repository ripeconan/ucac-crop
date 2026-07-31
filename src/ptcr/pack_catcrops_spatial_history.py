"""Pack source-only parcel geometry and neighboring previous-crop context."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ptcr.catcrops_context import _class_mapping, _optional_number, _read_rows
from ptcr.pack_catcrops import PARTITIONS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def neighborhood_previous_crop_features(
    centers: np.ndarray,
    previous_class: np.ndarray,
    *,
    num_classes: int,
    neighbors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return distance-weighted neighboring prior-crop histogram and coverage."""

    from scipy.spatial import cKDTree

    centers = np.asarray(centers, dtype=np.float64)
    previous = np.asarray(previous_class, dtype=np.int64)
    if centers.shape != (len(previous), 2):
        raise ValueError("centers must have shape [sample, 2]")
    if neighbors <= 0 or neighbors >= len(previous):
        raise ValueError("neighbors must be positive and smaller than sample count")
    distance, index = cKDTree(centers).query(centers, k=neighbors + 1, workers=-1)
    distance, index = distance[:, 1:], index[:, 1:]
    neighbor_class = previous[index]
    known = (neighbor_class >= 0) & (neighbor_class < num_classes)
    weight = np.exp(-distance / 2_000.0) * known
    histogram = np.zeros((len(previous), num_classes), dtype=np.float32)
    row = np.repeat(np.arange(len(previous)), neighbors)
    np.add.at(histogram, (row, neighbor_class.clip(0, num_classes - 1).reshape(-1)), weight.reshape(-1))
    histogram /= histogram.sum(axis=1, keepdims=True).clip(1e-6)
    coverage = known.mean(axis=1).astype(np.float32)
    mean_distance = distance.mean(axis=1).astype(np.float32)
    return histogram, coverage, mean_distance


def pack_spatial_history(
    packed_root: Path,
    raw_root: Path,
    output: Path,
    *,
    neighbors: int,
) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite spatial context: {output}")
    import geopandas as gpd

    manifest = json.loads((packed_root / "manifest.json").read_text(encoding="utf-8"))
    parcel_ids = np.load(packed_root / "parcel_ids.npy", mmap_mode="r")
    class_mapping = _class_mapping(raw_root / "classmapping.csv")
    num_classes = len(manifest["class_names"])
    features = np.zeros((len(parcel_ids), 2 + 1 + num_classes + 2), dtype=np.float32)
    municipality_values: set[int] = set()
    source_municipality: list[tuple[int, int]] = []

    for year, region_name in PARTITIONS:
        if year != 2022:
            continue
        partition = manifest["partitions"][f"{year}_{region_name}"]
        start, stop = int(partition["start"]), int(partition["stop"])
        rows = _read_rows(raw_root / str(year) / "L2A" / f"{region_name}.csv")
        metadata = {int(row["id"]): row for row in rows}
        parcels = gpd.read_file(raw_root / str(year) / f"{region_name}.shp")
        parcels = parcels.set_index(parcels["ID"].astype(np.int64), drop=False)
        ordered_ids = np.asarray(parcel_ids[start:stop], dtype=np.int64)
        if len(rows) != len(ordered_ids) or not set(ordered_ids).issubset(parcels.index):
            raise ValueError(f"spatial alignment failed for {year}_{region_name}")
        ordered = parcels.loc[ordered_ids]
        geometry = ordered.geometry
        center = np.column_stack([geometry.centroid.x, geometry.centroid.y])
        area = geometry.area.to_numpy(dtype=np.float64).clip(1.0)
        perimeter = geometry.length.to_numpy(dtype=np.float64).clip(1.0)
        compactness = (4.0 * math.pi * area / perimeter**2).clip(0.0, 1.0)
        previous = np.full(len(ordered_ids), -1, dtype=np.int64)
        municipality = np.zeros(len(ordered_ids), dtype=np.int64)
        for index, parcel_id in enumerate(ordered_ids):
            row = metadata[int(parcel_id)]
            value = _optional_number(row.get("pcrop_code"))
            if value is not None and int(value) in class_mapping:
                previous[index] = class_mapping[int(value)]
            municipality[index] = int(float(row.get("mun_code") or 0))
        histogram, coverage, mean_distance = neighborhood_previous_crop_features(
            center, previous, num_classes=num_classes, neighbors=neighbors
        )
        features[start:stop, 0] = np.log1p(area)
        features[start:stop, 1] = compactness
        features[start:stop, 3 : 3 + num_classes] = histogram
        features[start:stop, 3 + num_classes] = coverage
        features[start:stop, 4 + num_classes] = np.log1p(mean_distance)
        municipality_values.update(int(value) for value in municipality if value > 0)
        source_municipality.extend(
            (start + i, int(municipality[i])) for i in range(len(ordered_ids))
        )

    municipality_mapping = {value: index + 1 for index, value in enumerate(sorted(municipality_values))}
    for row, municipality in source_municipality:
        features[row, 2] = municipality_mapping.get(municipality, 0)

    output.mkdir(parents=True)
    np.save(output / "features.npy", features)
    result: dict[str, object] = {
        "schema_version": 1,
        "samples": len(features),
        "source_samples": int(manifest["partitions"]["2022_lleida"]["stop"]),
        "neighbors": neighbors,
        "columns": [
            "log_area",
            "compactness",
            "municipality_index",
            *[f"neighbor_previous_class_fraction_{index}" for index in range(num_classes)],
            "neighbor_previous_known_fraction",
            "log_mean_neighbor_distance_m",
        ],
        "municipality_mapping": municipality_mapping,
        "target_data_read": False,
        "target_rows_filled": False,
        "features_sha256": _sha256(output / "features.npy"),
        "packed_manifest_sha256": _sha256(packed_root / "manifest.json"),
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(pack_spatial_history(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
