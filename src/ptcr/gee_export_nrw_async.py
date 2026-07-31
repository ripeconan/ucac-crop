#!/usr/bin/env python3
"""Asynchronous multi-cutoff GEE table exports for NRW B0.

Each task stacks every causal cutoff for one sensor/year/orbit into a single image,
reduces it over a bounded client-side parcel batch, strips geometry, and exports a
CSV to a uniquely named Google Drive folder. Client-side batching keeps task
submission below the 10 MiB request limit; GEE batch tasks survive local proxy loss.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import ee
import httplib2
import pandas as pd
import requests
from google.auth.transport.requests import Request as GoogleAuthRequest
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google_auth_httplib2 import AuthorizedHttp
from pyproj import Transformer
from shapely import from_wkb

from .gee_extract_nrw import (
    S2_BANDS,
    _geom_sha,
    causal_window,
    geom_to_ee,
    git_commit,
    grid_dates,
    s1_image,
    s2_image,
    sha256_file,
)

S2_EXPORT_BANDS = S2_BANDS + ["vpix", "vmask", "avail", "nimg"]
S1_EXPORT_BANDS = ["VV", "VH", "vpix", "vmask", "avail", "norb", "s1inc", "nimg"]
NRW_S1_RELATIVE_ORBITS = {
    "ASCENDING": (15, 117),
    "DESCENDING": (66, 139),
}


def initialize_ee(project: str, attempts: int = 6) -> None:
    """Initialize GEE with bounded retry for the local SSH proxy tunnel."""
    last_error = None
    for attempt in range(attempts):
        try:
            ee.Initialize(project=project)
            return
        except Exception as exc:
            last_error = exc
            if attempt + 1 == attempts:
                break
            delay = min(2 ** attempt, 30)
            print(f"retry GEE initialize in {delay}s: {type(exc).__name__}", flush=True)
            time.sleep(delay)
    raise last_error


def cutoff_prefix(d: date) -> str:
    return "c" + d.strftime("%Y%m%d")


def prefixed_band_names(d: date, sensor: str) -> list[str]:
    bands = S2_EXPORT_BANDS if sensor == "S2" else S1_EXPORT_BANDS
    prefix = cutoff_prefix(d)
    return [f"{prefix}_{b}" for b in bands]


def _atomic_json(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def load_async_features(
    subset_csv: str,
    source_parquet: str,
    max_parcels: int,
    min_area_ha: float,
    core_buffer_m: float,
    min_core_area_m2: float,
):
    """Build full + geometry-only core-eligible features and a compact bbox."""
    sub = pd.read_csv(subset_csv)
    src = pd.read_parquet(source_parquet, columns=["ID", "geometry"])
    sub["ID"] = pd.to_numeric(sub["ID"], errors="coerce").astype("Int64")
    src["ID"] = pd.to_numeric(src["ID"], errors="coerce").astype("Int64")
    merged = sub.merge(src, on="ID", how="inner").dropna(subset=["geometry"])
    merged["AREA_HA"] = pd.to_numeric(merged["AREA_HA"], errors="coerce")
    merged = merged[merged["AREA_HA"] >= min_area_ha]
    if max_parcels > 0:
        merged = merged.head(max_parcels)

    transformer = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    features, ids, repairs = [], [], []
    minx = miny = float("inf")
    maxx = maxy = float("-inf")
    n_core = 0
    for _, row in merged.iterrows():
        try:
            geom = from_wkb(row["geometry"])
        except Exception:
            continue
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
            repairs.append({"pid": int(row["ID"]), "repair": "buffer(0)"})
        ee_geom = geom_to_ee(geom, transformer)
        if ee_geom is None:
            continue
        pid = int(row["ID"])
        features.append(ee.Feature(ee_geom, {
            "pid": pid, "kind": "full", "area_m2": float(geom.area),
            "geom_sha": _geom_sha(geom),
        }))
        ids.append(pid)
        gx0, gy0, gx1, gy1 = geom.bounds
        minx, miny = min(minx, gx0), min(miny, gy0)
        maxx, maxy = max(maxx, gx1), max(maxy, gy1)
        core = geom.buffer(-core_buffer_m)
        if core is not None and not core.is_empty and core.is_valid and core.area >= min_core_area_m2:
            core_ee = geom_to_ee(core, transformer)
            if core_ee is not None:
                features.append(ee.Feature(core_ee, {
                    "pid": pid, "kind": "core", "area_m2": float(core.area),
                    "geom_sha": _geom_sha(core),
                }))
                n_core += 1
    if not features:
        raise ValueError("No eligible NRW features were loaded")

    xs = [minx, minx, maxx, maxx]
    ys = [miny, maxy, miny, maxy]
    lons, lats = transformer.transform(xs, ys)
    pad = 0.01
    bounds = ee.Geometry.Rectangle([
        float(min(lons)) - pad, float(min(lats)) - pad,
        float(max(lons)) + pad, float(max(lats)) + pad,
    ], geodesic=False)
    return features, ids, n_core, repairs, bounds


def stacked_cutoff_image(sensor: str, year: int, orbit: str | None, bounds, grid_days: int,
                         s2_trail_days: int, s1_trail_days: int,
                         relative_orbit: int | None = None):
    dates = grid_dates(year, grid_days)
    images = []
    names = []
    trail = s2_trail_days if sensor == "S2" else s1_trail_days
    for d in dates:
        start, end = causal_window(d, year, trail)
        image, nimg = (s2_image(year, start, end, bounds) if sensor == "S2"
                       else s1_image(year, start, end, orbit, bounds, relative_orbit))
        image = image.addBands(ee.Image.constant(nimg).rename("nimg"))
        renamed = prefixed_band_names(d, sensor)
        image = image.select(S2_EXPORT_BANDS if sensor == "S2" else S1_EXPORT_BANDS).rename(renamed)
        images.append(image)
        names.extend(renamed)
    return ee.Image.cat(images), dates, names


def drive_service(credentials):
    """Build a Drive client that explicitly honors the task-local HTTP proxy."""
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if not proxy_url:
        return build("drive", "v3", credentials=credentials, cache_discovery=False)
    parsed = urlparse(proxy_url)
    proxy = httplib2.ProxyInfo(
        proxy_type=httplib2.socks.PROXY_TYPE_HTTP,
        proxy_host=parsed.hostname,
        proxy_port=parsed.port,
        proxy_rdns=True,
    )
    http = AuthorizedHttp(credentials, http=httplib2.Http(proxy_info=proxy))
    return build("drive", "v3", http=http, cache_discovery=False)


def ensure_drive_folder(credentials, folder_name: str) -> tuple[object, str]:
    service = drive_service(credentials)
    escaped = folder_name.replace("'", "\\'")
    query = f"name='{escaped}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    found = service.files().list(q=query, fields="files(id,name,createdTime)").execute().get("files", [])
    if len(found) > 1:
        raise RuntimeError(f"Drive folder name is ambiguous: {folder_name} ({len(found)} matches)")
    if found:
        return service, found[0]["id"]
    meta = {"name": folder_name, "mimeType": "application/vnd.google-apps.folder"}
    created = service.files().create(body=meta, fields="id").execute()
    return service, created["id"]


def task_statuses(task_ids: list[str]) -> list[dict]:
    if not task_ids:
        return []
    return ee.data.getTaskStatus(task_ids)


def drive_files_for_prefix(service, folder_id: str, prefix: str) -> list[dict]:
    escaped = prefix.replace("'", "\\'")
    query = f"'{folder_id}' in parents and name contains '{escaped}' and trashed=false"
    result = service.files().list(
        q=query, fields="files(id,name,mimeType,size,md5Checksum,createdTime)",
        pageSize=1000).execute()
    return sorted(result.get("files", []), key=lambda item: item["name"])


def drive_files_in_folder(service, folder_id: str) -> list[dict]:
    """List a task folder once; per-prefix Drive queries are slow through the proxy."""
    query = f"'{folder_id}' in parents and trashed=false"
    files = []
    token = None
    while True:
        result = service.files().list(
            q=query, fields="nextPageToken,files(id,name,mimeType,size,md5Checksum,createdTime)",
            pageSize=1000, pageToken=token).execute()
        files.extend(result.get("files", []))
        token = result.get("nextPageToken")
        if not token:
            return sorted(files, key=lambda item: item["name"])


def select_manifest_drive_file(task: dict, files: list[dict]) -> tuple[dict, list[dict]]:
    """Bind duplicate Drive names to the manifest task by creation time.

    A process interrupted after ``task.start`` but before the atomic manifest write can
    leave an orphan export with the same filename.  Such a file necessarily predates
    the resumed manifest task.  Never concatenate duplicate candidates.
    """
    if not files:
        raise FileNotFoundError(f"No Drive output for {task['file_name_prefix']}")
    if len(files) == 1:
        return files[0], files
    submitted = datetime.fromisoformat(task["submitted_utc"].replace("Z", "+00:00"))
    eligible = []
    for item in files:
        created = datetime.fromisoformat(item["createdTime"].replace("Z", "+00:00"))
        if created >= submitted:
            eligible.append((created - submitted, item))
    if not eligible:
        raise RuntimeError(
            f"All duplicate Drive files predate manifest task {task['description']}")
    eligible.sort(key=lambda pair: pair[0])
    return eligible[0][1], files


def _download_drive_file(service, remote: dict, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    remote_size = int(remote.get("size") or 0)
    if destination.exists() and (not remote_size or destination.stat().st_size == remote_size):
        return {
            "drive_file_id": remote["id"], "name": remote["name"],
            "bytes": destination.stat().st_size,
            "md5": remote.get("md5Checksum"), "sha256": sha256_file(destination),
            "local_path": str(destination),
        }
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error = None
    for attempt in range(6):
        try:
            request = service.files().get_media(fileId=remote["id"])
            with partial.open("wb") as handle:
                downloader = MediaIoBaseDownload(handle, request, chunksize=16 << 20)
                done = False
                while not done:
                    progress, done = downloader.next_chunk(num_retries=5)
                    if progress:
                        print(f"  {remote['name']}: {progress.progress() * 100:.1f}%", flush=True)
            last_error = None
            break
        except Exception as exc:  # proxy tunnels may drop mid-response
            last_error = exc
            if partial.exists():
                partial.unlink()
            if attempt == 5:
                break
            delay = min(2 ** attempt, 30)
            print(f"  retry download {remote['name']} in {delay}s: {type(exc).__name__}",
                  flush=True)
            time.sleep(delay)
    if last_error is not None:
        raise last_error
    os.replace(partial, destination)
    return {
        "drive_file_id": remote["id"], "name": remote["name"],
        "bytes": destination.stat().st_size,
        "md5": remote.get("md5Checksum"), "sha256": sha256_file(destination),
        "local_path": str(destination),
    }


def _download_drive_file_http(
    session: requests.Session,
    bearer_token: str,
    remote: dict,
    destination: Path,
) -> dict:
    """Download one Drive blob over requests without per-thread OAuth startup.

    The Drive discovery/selection step still uses the authenticated API client.  Only
    the media transfer uses this direct endpoint; the already refreshed bearer token
    is immutable and therefore safe to share across worker-local Sessions.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    remote_size = int(remote.get("size") or 0)
    remote_md5 = remote.get("md5Checksum")
    if destination.exists() and (not remote_size or destination.stat().st_size == remote_size):
        if remote_md5:
            local_md5 = hashlib.md5(destination.read_bytes()).hexdigest()
            if local_md5 != remote_md5:
                raise RuntimeError(
                    f"Existing file MD5 mismatch for {destination.name}: "
                    f"{local_md5} != {remote_md5}")
        return {
            "drive_file_id": remote["id"], "name": remote["name"],
            "bytes": destination.stat().st_size,
            "md5": remote_md5, "sha256": sha256_file(destination),
            "local_path": str(destination),
        }

    partial = destination.with_suffix(destination.suffix + ".part")
    url = f"https://www.googleapis.com/drive/v3/files/{remote['id']}?alt=media"
    last_error = None
    for attempt in range(6):
        md5 = hashlib.md5()
        sha256 = hashlib.sha256()
        downloaded = 0
        next_report = 0.25
        try:
            with session.get(
                url,
                headers={"Authorization": f"Bearer {bearer_token}"},
                stream=True,
                timeout=(30, 120),
            ) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=2 << 20):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        md5.update(chunk)
                        sha256.update(chunk)
                        downloaded += len(chunk)
                        if remote_size and downloaded / remote_size >= next_report:
                            print(
                                f"  {remote['name']}: "
                                f"{min(100.0, downloaded / remote_size * 100):.1f}%",
                                flush=True,
                            )
                            next_report += 0.25
            if remote_size and downloaded != remote_size:
                raise RuntimeError(
                    f"Downloaded size mismatch for {remote['name']}: "
                    f"{downloaded} != {remote_size}")
            if remote_md5 and md5.hexdigest() != remote_md5:
                raise RuntimeError(
                    f"Downloaded MD5 mismatch for {remote['name']}: "
                    f"{md5.hexdigest()} != {remote_md5}")
            os.replace(partial, destination)
            return {
                "drive_file_id": remote["id"], "name": remote["name"],
                "bytes": downloaded, "md5": remote_md5,
                "sha256": sha256.hexdigest(), "local_path": str(destination),
            }
        except Exception as exc:  # proxy tunnels may drop mid-response
            last_error = exc
            if partial.exists():
                partial.unlink()
            if attempt == 5:
                break
            delay = min(2 ** attempt, 30)
            print(
                f"  retry HTTP download {remote['name']} in {delay}s: "
                f"{type(exc).__name__}", flush=True)
            time.sleep(delay)
    raise last_error


def submit(args) -> None:
    initialize_ee(args.project)
    credentials = ee.data.get_persistent_credentials()
    _, folder_id = ensure_drive_folder(credentials, args.drive_folder)
    features, ids, n_core, repairs, bounds = load_async_features(
        args.subset, args.source, args.max_parcels, args.min_area_ha,
        args.core_buffer_m, args.min_core_area_m2)
    subset_ids = pd.read_csv(args.subset)["ID"].astype(int).sort_values().tolist()
    extracted_ids = sorted(ids)
    code_sha = sha256_file(__file__)
    common = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "project": args.project,
        "drive_folder": args.drive_folder,
        "drive_folder_id": folder_id,
        "source": os.path.basename(args.source),
        "source_sha256": sha256_file(args.source),
        "subset": os.path.basename(args.subset),
        "subset_sha256": sha256_file(args.subset),
        "subset_id_sha256": hashlib.sha256((",".join(map(str, subset_ids))).encode()).hexdigest(),
        "extracted_id_sha256": hashlib.sha256((",".join(map(str, extracted_ids))).encode()).hexdigest(),
        "code_commit": git_commit(),
        "async_code_sha256": code_sha,
        "extractor_code_sha256": sha256_file(Path(__file__).with_name("gee_extract_nrw.py")),
        "grid_days": args.grid_days,
        "s2_trail_days": args.s2_trail_days,
        "s1_trail_days": args.s1_trail_days,
        "scale": args.scale,
        "tile_scale": args.tile_scale,
        "max_pixels_per_region": args.max_pixels_per_region,
        "min_area_ha": args.min_area_ha,
        "core_buffer_m": args.core_buffer_m,
        "min_core_area_m2": args.min_core_area_m2,
        "max_parcels": args.max_parcels,
        "n_parcels": len(ids),
        "n_core": n_core,
        "n_features": len(features),
        "feature_batch_size": args.feature_batch_size,
        "geometry_repairs": repairs[:50],
        "tasks": [],
    }
    manifest_path = Path(args.manifest)
    if args.resume and args.force_manifest:
        raise ValueError("--resume and --force-manifest are mutually exclusive")
    if manifest_path.exists():
        if not args.resume and not args.force_manifest:
            raise FileExistsError(f"Manifest already exists: {manifest_path}")
        if args.resume:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            immutable = ("project", "drive_folder", "source_sha256", "subset_sha256",
                         "grid_days", "s2_trail_days", "s1_trail_days", "scale",
                         "min_area_ha", "core_buffer_m", "min_core_area_m2",
                         "max_parcels", "feature_batch_size", "max_pixels_per_region")
            mismatches = [key for key in immutable if previous.get(key) != common.get(key)]
            if mismatches:
                raise ValueError(f"Cannot resume manifest; config mismatch: {mismatches}")
            common = previous
            common.setdefault("resume_utc", []).append(
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            common.setdefault("resume_code_sha256", []).append(code_sha)

    existing_descriptions = {item["description"] for item in common["tasks"]}

    sensors = [args.sensor]
    years = [int(x) for x in args.years.split(",")]
    orbits = ([x.strip() for x in args.orbits.split(",")] if args.sensor == "S1" else [None])
    requested_relative_orbits = ({int(x) for x in args.relative_orbits.split(",") if x.strip()}
                                 if args.sensor == "S1" else set())
    for year in years:
        for sensor in sensors:
            for orbit in orbits:
                relative_orbits = (NRW_S1_RELATIVE_ORBITS[orbit]
                                   if sensor == "S1" else (None,))
                if requested_relative_orbits:
                    relative_orbits = tuple(
                        item for item in relative_orbits if item in requested_relative_orbits)
                    if not relative_orbits:
                        continue
                for relative_orbit in relative_orbits:
                    stack, dates, band_names = stacked_cutoff_image(
                        sensor, year, orbit, bounds, args.grid_days,
                        args.s2_trail_days, args.s1_trail_days, relative_orbit)
                    selectors = ["pid", "kind", "geom_sha", "area_m2"] + band_names
                    chunks = [features[i:i + args.feature_batch_size]
                              for i in range(0, len(features), args.feature_batch_size)]
                    if args.max_batches > 0:
                        chunks = chunks[:args.max_batches]
                    orbit_tag = orbit or "NA"
                    relative_tag = f"_r{relative_orbit:03d}" if relative_orbit is not None else ""
                    for batch_idx, chunk in enumerate(chunks):
                        prefix = (f"nrw_b0_{sensor}_{orbit_tag}{relative_tag}_"
                                  f"{year}_b{batch_idx:03d}")
                        if prefix in existing_descriptions:
                            continue
                        collection = stack.reduceRegions(
                            collection=ee.FeatureCollection(chunk),
                            reducer=ee.Reducer.mean(),
                            scale=args.scale,
                            tileScale=args.tile_scale,
                            maxPixelsPerRegion=args.max_pixels_per_region,
                        ).map(lambda feature: feature.setGeometry(None))
                        task = ee.batch.Export.table.toDrive(
                            collection=collection,
                            description=prefix,
                            folder=args.drive_folder,
                            fileNamePrefix=prefix,
                            fileFormat="CSV",
                            selectors=selectors,
                        )
                        task.start()
                        entry = {
                            "task_id": task.id,
                            "description": prefix,
                            "file_name_prefix": prefix,
                            "sensor": sensor,
                            "orbit": orbit,
                            "relative_orbit": relative_orbit,
                            "year": year,
                            "batch_index": batch_idx,
                            "n_features": len(chunk),
                            "cutoffs": [d.isoformat() for d in dates],
                            "n_export_bands": len(band_names),
                            "submitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                        common["tasks"].append(entry)
                        existing_descriptions.add(prefix)
                        _atomic_json(common, manifest_path)
                        print(f"submitted {prefix}: task={task.id} features={len(chunk)} "
                              f"bands={len(band_names)}", flush=True)
    states = task_statuses([x["task_id"] for x in common["tasks"]])
    print(json.dumps({"manifest": str(manifest_path), "folder_id": folder_id,
                      "states": [x.get("state") for x in states]}, indent=2))


def status(args) -> None:
    initialize_ee(args.project)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    statuses = {x["id"]: x for x in task_statuses([t["task_id"] for t in manifest["tasks"]])}
    counts = {}
    for task in manifest["tasks"]:
        state = statuses.get(task["task_id"], {}).get("state", "UNKNOWN")
        task["state"] = state
        remote = statuses.get(task["task_id"], {})
        if remote.get("error_message"):
            task["error_message"] = remote["error_message"]
        counts[state] = counts.get(state, 0) + 1
    manifest["last_status_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_json(manifest, manifest_path)
    print(json.dumps({"counts": counts, "tasks": manifest["tasks"]}, indent=2))


def download(args) -> None:
    # A completed Drive export is itself the durable completion signal.  Avoid a
    # redundant GEE task-status round trip here: querying hundreds of old task IDs is
    # both slow and less reliable through the SSH proxy than listing the exact Drive
    # outputs that will be size/MD5 verified below.
    print("download control: loading persistent Google credentials", flush=True)
    credentials = ee.data.get_persistent_credentials()
    # Refresh once in the main thread.  Workers share only the resulting immutable
    # token, avoiding the serialized OAuth/discovery startup that defeated the first
    # threaded implementation.
    credentials.refresh(GoogleAuthRequest())
    bearer_token = credentials.token
    if not bearer_token:
        raise RuntimeError("Google credentials refresh returned no bearer token")
    print("download control: listing Drive export folder", flush=True)
    service = drive_service(credentials)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    destination = Path(args.download_dir)
    destination.mkdir(parents=True, exist_ok=True)
    folder_files = drive_files_in_folder(service, manifest["drive_folder_id"])
    selected_jobs = []
    for task in manifest["tasks"]:
        files = [item for item in folder_files
                 if item["name"].startswith(task["file_name_prefix"])]
        selected, candidates = select_manifest_drive_file(task, files)
        task["state"] = "DRIVE_OUTPUT_PRESENT"
        if len(candidates) > 1:
            task["drive_duplicate_candidates"] = candidates
            task["drive_selected_file_id"] = selected["id"]
        task["downloads"] = []
        selected_jobs.append((task["task_id"], selected))

    print(
        f"download control: bound {len(selected_jobs)}/{len(manifest['tasks'])} "
        "manifest tasks to Drive files; starting verified media transfer",
        flush=True,
    )

    tasks_by_id = {task["task_id"]: task for task in manifest["tasks"]}
    worker_local = threading.local()

    def _fetch(job):
        task_id, remote = job
        target = destination / remote["name"]
        if not hasattr(worker_local, "session"):
            worker_local.session = requests.Session()
        return task_id, _download_drive_file_http(
            worker_local.session, bearer_token, remote, target)

    with ThreadPoolExecutor(max_workers=args.download_workers) as executor:
        futures = [executor.submit(_fetch, job) for job in selected_jobs]
        for future in as_completed(futures):
            task_id, downloaded = future.result()
            tasks_by_id[task_id]["downloads"] = [downloaded]
            completed = sum(bool(task.get("downloads")) for task in manifest["tasks"])
            print(f"downloaded {completed}/{len(manifest['tasks'])}: {downloaded['name']}",
                  flush=True)
            _atomic_json(manifest, manifest_path)
    print(json.dumps({"download_dir": str(destination),
                      "files": sum(len(t.get('downloads', [])) for t in manifest['tasks'])}, indent=2))


def _epoch_ms_to_doy(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, unit="ms", utc=True, errors="coerce")
    return timestamps.dt.dayofyear.astype("Float64")


def wide_csv_to_long(csv_path: Path, task: dict, scale: int) -> pd.DataFrame:
    wide = pd.read_csv(csv_path)
    required = {"pid", "kind", "geom_sha", "area_m2"}
    if not required.issubset(wide.columns):
        raise AssertionError(f"Missing ID columns in {csv_path}: {required - set(wide.columns)}")
    sensor = task["sensor"]
    orbit = task.get("orbit")
    relative_orbit = task.get("relative_orbit")
    year = int(task["year"])
    trail = 10 if sensor == "S2" else 6
    value_bands = S2_BANDS if sensor == "S2" else ["VV", "VH"]
    frames = []
    for cutoff_text in task["cutoffs"]:
        cutoff = date.fromisoformat(cutoff_text)
        prefix = cutoff_prefix(cutoff) + "_"
        columns = [name for name in wide.columns if name.startswith(prefix)]
        expected = set(prefixed_band_names(cutoff, sensor))
        if set(columns) != expected:
            raise AssertionError(
                f"Cutoff {cutoff_text} columns mismatch: missing={expected-set(columns)} extra={set(columns)-expected}")
        part = wide[["pid", "kind", "geom_sha", "area_m2"] + columns].copy()
        part.rename(columns={name: name[len(prefix):] for name in columns}, inplace=True)
        nimg = part.pop("nimg")
        vpix = part.pop("vpix")
        vmask = part.pop("vmask")
        avail = part.pop("avail")
        start = max(date(year, 1, 1), cutoff - timedelta(days=trail))
        part["area_ha"] = part["area_m2"] / 10000.0
        part["year"] = year
        part["cutoff"] = cutoff.isoformat()
        part["window_start"] = start.isoformat()
        part["sensor"] = sensor
        part["region_n_acq"] = nimg.round().astype("Int64")
        part["mean_valid_acq_per_pixel"] = vpix
        part["valid_fraction"] = vpix / nimg.replace(0, pd.NA)
        part["valid_pixel_fraction"] = vmask
        part["estimated_valid_pixel_count"] = (
            vmask * part["area_m2"] / (scale ** 2)).round().astype("Int64")
        part["region_mean_acq_doy"] = _epoch_ms_to_doy(avail)
        if sensor == "S1":
            part["orbit"] = orbit
            part["relative_orbit"] = relative_orbit
            part["n_orbits"] = part.pop("norb")
            part["mean_incidence_deg"] = part.pop("s1inc")
        frames.append(part)
    long = pd.concat(frames, ignore_index=True)
    ordered = ["pid", "kind", "geom_sha", "area_m2", "area_ha", "year", "cutoff",
               "window_start", "sensor", "region_n_acq", "mean_valid_acq_per_pixel",
               "valid_fraction", "valid_pixel_fraction", "estimated_valid_pixel_count",
               "region_mean_acq_doy"]
    if sensor == "S1":
        ordered += ["orbit", "relative_orbit", "n_orbits", "mean_incidence_deg"]
    ordered += value_bands
    return long[ordered]


def convert(args) -> None:
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = Path(args.convert_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = []
    for task in manifest["tasks"]:
        downloads = task.get("downloads", [])
        if not downloads:
            raise RuntimeError(f"Task {task['description']} has no downloaded files")
        pieces = [wide_csv_to_long(Path(item["local_path"]), task, manifest["scale"])
                  for item in downloads]
        frame = pd.concat(pieces, ignore_index=True)
        expected = task["n_features"] * len(task["cutoffs"])
        if len(frame) != expected:
            raise AssertionError(f"{task['description']} rows {len(frame)} != {expected}")
        keys = (["pid", "kind", "cutoff", "orbit", "relative_orbit"]
                if task["sensor"] == "S1" else ["pid", "kind", "cutoff"])
        if frame.duplicated(keys).any():
            raise AssertionError(f"Duplicate keys in {task['description']}")
        if task["sensor"] == "S1":
            mixed = frame.n_orbits.dropna().gt(1).sum()
            if mixed:
                raise RuntimeError(
                    f"ABORT frozen S1 rule: {mixed} rows have n_orbits>1 in {task['description']}")
        output = out_dir / f"{task['description']}.parquet"
        tmp = output.with_suffix(output.suffix + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, output)
        entry = {"task": task["description"], "path": str(output),
                 "rows": len(frame), "sha256": sha256_file(output)}
        task["converted"] = entry
        converted.append(entry)
        _atomic_json(manifest, manifest_path)
    print(json.dumps({"converted": converted}, indent=2))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["submit", "status", "download", "convert"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--project", default="heroic-bucksaw-469708-u5")
    ap.add_argument("--subset", default="data_sources/nrw_b0_subset_v2.csv")
    ap.add_argument("--source", default="data_sources/nrw_field/downloads/Crop_Sequences_NRW_2019_2024.parquet")
    ap.add_argument("--sensor", choices=["S2", "S1"], default="S1")
    ap.add_argument("--years", default="2022")
    ap.add_argument("--orbits", default="ASCENDING,DESCENDING")
    ap.add_argument(
        "--relative-orbits", default="",
        help="Optional comma-separated NRW relative-orbit IDs; empty uses all frozen channels.")
    ap.add_argument("--drive-folder", default="ptcr_nrw_b0_async_20260729")
    ap.add_argument("--max-parcels", type=int, default=0)
    ap.add_argument("--feature-batch-size", type=int, default=1000)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--grid-days", type=int, default=6)
    ap.add_argument("--s2-trail-days", type=int, default=10)
    ap.add_argument("--s1-trail-days", type=int, default=6)
    ap.add_argument("--min-area-ha", type=float, default=0.10)
    ap.add_argument("--core-buffer-m", type=float, default=10.0)
    ap.add_argument("--min-core-area-m2", type=float, default=400.0)
    ap.add_argument("--scale", type=int, default=20)
    ap.add_argument("--tile-scale", type=int, default=4)
    ap.add_argument("--max-pixels-per-region", type=int, default=1000000)
    ap.add_argument("--force-manifest", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--download-dir", default="data_sources/nrw_field/downloads/nrw_async_raw")
    ap.add_argument("--download-workers", type=int, default=1)
    ap.add_argument("--convert-dir", default="data_sources/nrw_field/downloads/nrw_async_long")
    return ap


def main() -> None:
    args = parser().parse_args()
    actions = {"submit": submit, "status": status, "download": download, "convert": convert}
    actions[args.action](args)


if __name__ == "__main__":
    main()
