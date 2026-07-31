#!/usr/bin/env python3
"""GEE field-scale S2/S1 extraction for the NRW B0 parcel subset (v4, review round 3).

Group-A fixes:
  - region_mean_acq_doy: the avail band is a REGION-level constant (mean acquisition
    DoY of the window's images), identical for all parcels at a cutoff. It is an
    audit field, NOT a per-parcel observation age, and must NOT enter the model.
  - S1: VV/VH + the `angle` band (per-parcel mean incidence, s1inc). Frozen rule: if
    any window has n_orbits>1 the run ABORTS (switch to relative-orbit channels).
  - estimated_valid_pixel_count (renamed): area/scale formula estimate, not a true
    pixel count from a reducer.
  - full_geom_sha256 / core_geom_sha256: full SHA-256 of the post-repair geometry,
    per kind (full and core), not a shared truncated WKB hash.
  - _validate is a HARD fail: asserts expected row count (n_features*n_cutoffs),
    raises on duplicate keys or out-of-range values.
  - Shards are namespaced by a config hash + written atomically (.tmp -> rename), so
    changing any parameter invalidates old shards.
"""
from __future__ import annotations
import argparse, os, time, hashlib, json, subprocess
from datetime import date, timedelta
import numpy as np
import pandas as pd
import ee
from pyproj import Transformer
from shapely import from_wkb, to_wkb

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S2_RANGE = (0.0, 20000.0)
S1_RANGE = (-50.0, 5.0)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def transform_ring(ring_xy, t):
    xs = [c[0] for c in ring_xy]
    ys = [c[1] for c in ring_xy]
    lons, lats = t.transform(xs, ys)
    return [[float(lo), float(la)] for lo, la in zip(lons, lats)]


def poly_rings(g, t):
    rings = [transform_ring(list(g.exterior.coords), t)]
    rings += [transform_ring(list(interior.coords), t) for interior in g.interiors]
    return rings


def geom_to_ee(g, t):
    if g is None or g.is_empty:                      # is None checked FIRST
        return None
    if g.geom_type == "Polygon":
        return ee.Geometry.Polygon(poly_rings(g, t))
    if g.geom_type == "MultiPolygon":
        return ee.Geometry.MultiPolygon([poly_rings(p, t) for p in g.geoms])
    return None


def _geom_sha(g):
    return hashlib.sha256(to_wkb(g)).hexdigest()     # full sha of post-repair geom


def _masked_template(bands):
    return ee.Image([ee.Image.constant(0).rename(b).updateMask(ee.Image.constant(0))
                     for b in bands])


def load_parcels(subset_csv, source_parquet, max_parcels, min_area_ha, core_buffer_m):
    sub = pd.read_csv(subset_csv)
    src = pd.read_parquet(source_parquet, columns=["ID", "geometry"])
    sub["ID"] = pd.to_numeric(sub["ID"], errors="coerce").astype("Int64")
    src["ID"] = pd.to_numeric(src["ID"], errors="coerce").astype("Int64")
    m = sub.merge(src, on="ID", how="inner").dropna(subset=["geometry"])
    if "AREA_HA" in sub.columns:
        m["AREA_HA"] = pd.to_numeric(m["AREA_HA"], errors="coerce")
        m = m[m["AREA_HA"] >= min_area_ha]
    if max_parcels and max_parcels > 0:
        m = m.head(max_parcels)
    t = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    feats, ids, n_core, geo_log = [], [], 0, []
    minx = miny = float("inf")
    maxx = maxy = float("-inf")
    for _, r in m.iterrows():
        try:
            g = from_wkb(r["geometry"])
        except Exception:
            continue
        if g is None or g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
            geo_log.append({"pid": int(r["ID"]), "repair": "buffer(0)"})
        full_geom = geom_to_ee(g, t)
        if full_geom is None:
            continue
        full_sha = _geom_sha(g)
        gx0, gy0, gx1, gy1 = g.bounds
        minx, miny = min(minx, gx0), min(miny, gy0)
        maxx, maxy = max(maxx, gx1), max(maxy, gy1)
        feats.append(ee.Feature(full_geom, {
            "pid": int(r["ID"]), "kind": "full", "area_m2": float(g.area),
            "geom_sha": full_sha}))
        ids.append(int(r["ID"]))
        try:
            core_g = g.buffer(-core_buffer_m)
        except Exception:
            core_g = None
        if (core_g is not None and not core_g.is_empty and core_g.is_valid and core_g.area > 0):
            core_geom = geom_to_ee(core_g, t)
            if core_geom is not None:
                feats.append(ee.Feature(core_geom, {
                    "pid": int(r["ID"]), "kind": "core", "area_m2": float(core_g.area),
                    "geom_sha": _geom_sha(core_g)}))
                n_core += 1
    if not feats:
        raise ValueError("No eligible parcel geometries were loaded")

    # Keep filterBounds small. Using FeatureCollection(feats).geometry() embeds every
    # complex parcel polygon in each compute request and defeats client-side batching,
    # causing GEE's 10 MiB request-payload limit to fire. A fixed region envelope is
    # sufficient for filtering Sentinel scenes and serializes to four coordinates.
    xs = [minx, minx, maxx, maxx]
    ys = [miny, maxy, miny, maxy]
    lons, lats = t.transform(xs, ys)
    pad_deg = 0.01
    region_bounds = ee.Geometry.Rectangle(
        [float(min(lons)) - pad_deg, float(min(lats)) - pad_deg,
         float(max(lons)) + pad_deg, float(max(lats)) + pad_deg],
        geodesic=False)
    return ee.FeatureCollection(feats), feats, ids, n_core, geo_log, region_bounds


def causal_window(d, year, trail_days):
    season_start = date(year, 1, 1)
    start = max(season_start, d - timedelta(days=trail_days))
    end = d + timedelta(days=1)  # exclusive -> includes day d
    return start, end


def grid_dates(year, step_days):
    d = date(year, 1, 1)
    out = []
    while d.year == year:
        out.append(d)
        d += timedelta(days=step_days)
    return out


def mask_s2(img):
    scl = img.select("SCL")
    clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    return img.updateMask(clear)


def _composite(col, bands, is_s1):
    nimg = col.size()
    extra = ["vpix", "vmask", "avail"] + (["norb", "s1inc"] if is_s1 else [])

    def _full():
        if is_s1:
            red = col.select(["VV", "VH"]).mean()
            s1inc = col.select("angle").mean().rename("s1inc")
            norb = ee.Image.constant(col.distinct("relativeOrbitNumber_start").size()).rename("norb")
            vpix = col.select("VV").count().rename("vpix")
        else:
            red = col.median()
            vpix = col.select(bands[0]).count().rename("vpix")
        vmask = vpix.gt(0).rename("vmask")
        avail = ee.Image.constant(col.aggregate_mean("system:time_start")).rename("avail")
        img = red.addBands([vpix, vmask, avail], overwrite=True)
        if is_s1:
            img = img.addBands([norb, s1inc], overwrite=True)
        return img

    img = ee.Image(ee.Algorithms.If(nimg.eq(0), _masked_template(bands + extra), _full()))
    return img, nimg


def s2_image(year, start, end, bounds):
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterDate(start.isoformat(), end.isoformat())
           .filterBounds(bounds).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 90))
           .map(mask_s2).select(S2_BANDS))
    return _composite(col, S2_BANDS, is_s1=False)


def s1_image(year, start, end, orbit, bounds, relative_orbit=None):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterDate(start.isoformat(), end.isoformat())
           .filterBounds(bounds)
           .filter(ee.Filter.eq("orbitProperties_pass", orbit))
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.And(
               ee.Filter.listContains("transmitterReceiverPolarisation", "VV"),
               ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
           .select(["VV", "VH", "angle"]))
    if relative_orbit is not None:
        col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", int(relative_orbit)))
    return _composite(col, ["VV", "VH"], is_s1=True)


def _reduce_once(img, fc, scale, n_retry=6):
    last = None
    for attempt in range(n_retry):
        try:
            rr = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale)
            return rr.getInfo()["features"]
        except Exception as e:
            last = e
            if "payload size exceeds" in str(e).lower():
                raise
            wait = min(2 ** attempt, 60)
            print(f"    retry {attempt+1}/{n_retry} in {wait}s ({type(e).__name__}: {str(e)[:70]})")
            time.sleep(wait)
    raise last


def reduce_retry(img, feats_list, scale, batch_size=1500):
    """Run reduceRegions in client-side batches with payload-aware subdivision.

    The initial batch size controls throughput. If one complex-polygon batch still
    exceeds GEE's 10 MiB request limit, split only that batch in half recursively.
    This preserves feature order and avoids penalizing all requests for a few large
    geometries. Transient failures remain handled by ``_reduce_once``.
    """
    def _reduce_chunk(chunk_feats):
        try:
            return _reduce_once(img, ee.FeatureCollection(chunk_feats), scale)
        except Exception as exc:
            if "payload size exceeds" not in str(exc).lower() or len(chunk_feats) <= 1:
                raise
            mid = len(chunk_feats) // 2
            print(f"    payload split: {len(chunk_feats)} -> {mid}+{len(chunk_feats)-mid}")
            return _reduce_chunk(chunk_feats[:mid]) + _reduce_chunk(chunk_feats[mid:])

    out = []
    for i in range(0, len(feats_list), batch_size):
        out.extend(_reduce_chunk(feats_list[i:i + batch_size]))
    return out


def _epoch_to_doy(epoch_ms):
    if epoch_ms is None or epoch_ms == 0 or (isinstance(epoch_ms, float) and np.isnan(epoch_ms)):
        return None
    d = date.fromtimestamp(epoch_ms / 1000.0)
    return (d - date(d.year, 1, 1)).days + 1


def _validate(df, sensor, n_features, n_cutoffs):
    """HARD fail on row count, duplicate keys, out-of-range values."""
    expected = n_features * n_cutoffs
    if len(df) != expected:
        raise AssertionError(f"row count {len(df)} != expected {expected} ({n_features} feats x {n_cutoffs} cutoffs)")
    keys = ["pid", "kind", "cutoff"] + (["orbit"] if sensor == "S1" else [])
    dups = df.duplicated(subset=keys).sum()
    if dups:
        raise AssertionError(f"{dups} duplicate keys on {keys}")
    vbands = S2_BANDS if sensor == "S2" else ["VV", "VH"]
    lo, hi = (S2_RANGE if sensor == "S2" else S1_RANGE)
    oor = 0
    for b in vbands:
        s = df[b].dropna()
        oor += int(((s < lo) | (s > hi)).sum())
    if oor:
        raise AssertionError(f"{oor} out-of-range band values")
    miss = {b: float(df[b].isna().mean()) for b in vbands}
    print(f"    validate OK: rows={len(df)} (expected {expected}) mean_missing={np.mean(list(miss.values())):.3f}")
    return {"rows": int(len(df)), "expected": expected, "mean_missing": float(np.mean(list(miss.values())))}


def _atomic_parquet(df, path):
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--sensor", choices=["S2", "S1", "ALL"], default="S2")
    ap.add_argument("--max-parcels", type=int, default=0)
    ap.add_argument("--years", default="2022")
    ap.add_argument("--grid-days", type=int, default=6)
    ap.add_argument("--s2-trail-days", type=int, default=10)
    ap.add_argument("--s1-trail-days", type=int, default=6)
    ap.add_argument("--min-area-ha", type=float, default=0.10)
    ap.add_argument("--core-buffer-m", type=float, default=10.0)
    ap.add_argument("--scale", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1500)
    ap.add_argument("--project", default=None)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    last = None
    for attempt in range(6):
        try:
            (ee.Initialize(project=args.project) if args.project else ee.Initialize())
            print("ee initialized", f"(project={args.project})" if args.project else "")
            break
        except Exception as e:
            last = e
            wait = min(2 ** attempt, 60)
            print(f"init retry {attempt+1}/6 in {wait}s ({type(e).__name__})")
            time.sleep(wait)
    else:
        raise last

    fc, feats_list, ids, n_core, geo_log, region_bounds = load_parcels(
        args.subset, args.source, args.max_parcels, args.min_area_ha, args.core_buffer_m)
    n_features = len(feats_list)
    print(f"parcels={len(ids)} features(full+core)={n_features} core={n_core} repairs={len(geo_log)}")

    subset_ids = pd.read_csv(args.subset)["ID"].astype(int).sort_values().tolist()
    subset_id_sha = hashlib.sha256((",".join(map(str, subset_ids))).encode()).hexdigest()
    extracted_id_sha = hashlib.sha256((",".join(map(str, sorted(ids)))).encode()).hexdigest()

    years = [int(y) for y in args.years.split(",")]
    sensors = ["S2", "S1"] if args.sensor == "ALL" else [args.sensor]
    prov_common = {
        "source_parquet": os.path.basename(args.source), "source_sha256": sha256_file(args.source),
        "subset": os.path.basename(args.subset), "subset_sha256": sha256_file(args.subset),
        "subset_id_sha256": subset_id_sha,
        "extracted_id_sha256": extracted_id_sha,
        "code_commit": git_commit(), "project": args.project,
        "grid_days": args.grid_days, "s2_trail_days": args.s2_trail_days,
        "s1_trail_days": args.s1_trail_days, "min_area_ha": args.min_area_ha,
        "core_buffer_m": args.core_buffer_m, "scale": args.scale,
        "batch_size": args.batch_size, "max_parcels": args.max_parcels,
        "n_parcels": len(ids), "n_features_full_core": n_features,
        "geometry_repairs": geo_log[:50],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    shards_dir = args.out_prefix + "_shards"
    os.makedirs(shards_dir, exist_ok=True)

    for year in years:
        dates = grid_dates(year, args.grid_days)
        for sensor in sensors:
            orbits = ["ASCENDING", "DESCENDING"] if sensor == "S1" else [None]
            trail = args.s2_trail_days if sensor == "S2" else args.s1_trail_days
            bands = S2_BANDS if sensor == "S2" else ["VV", "VH"]
            for orbit in orbits:
                tag = f"{sensor}_{orbit}_" if sensor == "S1" else f"{sensor}_"
                out = f"{args.out_prefix}_{tag}{year}.parquet"
                if os.path.exists(out) and not args.force:
                    print(f"skip existing {out}")
                    continue
                coll = "COPERNICUS/S2_SR_HARMONIZED" if sensor == "S2" else "COPERNICUS/S1_GRD"
                cfg = {
                    "subset_id_sha256": subset_id_sha,
                    "extracted_id_sha256": extracted_id_sha,
                    "subset_csv_sha256": prov_common["subset_sha256"],
                    "source_sha256": prov_common["source_sha256"],
                    "code_sha256": sha256_file(__file__),
                    "code_commit": prov_common["code_commit"],
                    "sensor": sensor, "orbit": orbit, "year": year,
                    "grid_days": args.grid_days, "trail": trail,
                    "min_area_ha": args.min_area_ha, "core_buffer_m": args.core_buffer_m,
                    "scale": args.scale,
                    "batch_size": args.batch_size, "max_parcels": args.max_parcels,
                    "n_features_full_core": n_features,
                    "collection": coll,
                    "bands": S2_BANDS if sensor == "S2" else ["VV", "VH", "angle"],
                    "quality_filter": ("SCL_drop_3_8_9_10_11+CLOUDY_PIXEL_PERCENTAGE_lt_90")
                                      if sensor == "S2" else "IW+pass+VVVH+n_orbits_le_1",
                }
                cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
                t_chunk = time.time()
                shard_frames = []
                bounds = region_bounds
                for d in dates:
                    sh = f"{shards_dir}/{cfg_hash}_{tag}{year}_{d.isoformat()}.parquet"
                    if os.path.exists(sh) and not args.force:
                        shard_frames.append(pd.read_parquet(sh))
                        continue
                    start, end = causal_window(d, year, trail)
                    img, nimg = (s2_image(year, start, end, bounds) if sensor == "S2"
                                 else s1_image(year, start, end, orbit, bounds))
                    feats = reduce_retry(img, feats_list, args.scale, args.batch_size)
                    region_n_acq = int(nimg.getInfo()) if nimg is not None else 0
                    # frozen S1 control: abort if a window mixes >1 relative orbit
                    if sensor == "S1" and feats:
                        first_norb = feats[0]["properties"].get("norb")
                        if first_norb is not None and float(first_norb) > 1:
                            raise RuntimeError(
                                f"ABORT: {year} {orbit} {d.isoformat()} has n_orbits={first_norb}>1; "
                                "switch to relative-orbit channels (frozen rule).")
                    rows = []
                    for f in feats:
                        p = f["properties"]
                        mvapp = p.get("vpix")
                        vfrac = p.get("vmask")
                        area_m2 = p.get("area_m2")
                        est_vpc = (int(round(vfrac * area_m2 / (args.scale ** 2)))
                                   if (vfrac is not None and area_m2) else None)
                        row = {
                            "pid": p.get("pid"), "kind": p.get("kind"),
                            "geom_sha": p.get("geom_sha"), "area_m2": area_m2,
                            "area_ha": (area_m2 / 10000.0) if area_m2 else None,
                            "year": year, "cutoff": d.isoformat(),
                            "window_start": start.isoformat(), "sensor": sensor,
                            "region_n_acq": region_n_acq,
                            "mean_valid_acq_per_pixel": mvapp,
                            "valid_fraction": (mvapp / region_n_acq) if (region_n_acq and mvapp is not None) else None,
                            "valid_pixel_fraction": vfrac,
                            "estimated_valid_pixel_count": est_vpc,
                            "region_mean_acq_doy": _epoch_to_doy(p.get("avail")),
                        }
                        if sensor == "S1":
                            row["orbit"] = orbit
                            row["n_orbits"] = p.get("norb")
                            row["mean_incidence_deg"] = p.get("s1inc")
                        for b in bands:
                            row[b] = p.get(b)
                        rows.append(row)
                    sdf = pd.DataFrame(rows)
                    _atomic_parquet(sdf, sh)
                    shard_frames.append(sdf)
                    print(f"  {year} {sensor} {orbit or ''} {d.isoformat()}: region_n_acq={region_n_acq} rows={len(sdf)}")
                df = pd.concat(shard_frames, ignore_index=True)
                vinfo = _validate(df, sensor, n_features, len(dates))
                _atomic_parquet(df, out)
                prov = dict(prov_common)
                prov.update({"file": out, "rows": int(len(df)), "n_cutoffs": len(dates),
                             "trail_days": trail, "config_hash": cfg_hash, "validation": vinfo,
                             "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                with open(out + ".prov.json", "w") as fh:
                    json.dump(prov, fh, indent=2)
                print(f"=> {out}  shape={df.shape}  ({time.time()-t_chunk:.0f}s)")


if __name__ == "__main__":
    main()
