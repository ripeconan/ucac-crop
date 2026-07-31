#!/usr/bin/env python3
"""Freeze the NRW B0 parcel subset (v2, review-corrected).

Changes vs v1 (per P0/P1/P2 review):
  - eligible = CODE_2019..CODE_2022 ALL non-null (was 2019 + >=1 of 2020-22).
  - min-area filter (>=0.10 ha), frozen不看模型结果.
  - 2-km spatial-block id assigned per parcel (for the field+block 3-way split).
  - 2024 carried as a LOCKED temporal-holdout label, NOT used in eligibility.
  - subset SHA-256 (sorted IDs); named candidate (not final) until P0-2 resolved.
  - "density-selected; rotation/stable audited, not optimized".

Still a spatially-contiguous density-grown region (BFS from densest 10-km cell).
"""
from __future__ import annotations
import sys, os, json, hashlib
import numpy as np
import pandas as pd
from shapely import from_wkb, centroid, get_x, get_y

PARQUET = sys.argv[1] if len(sys.argv) > 1 else "Crop_Sequences_NRW_2019_2024.parquet"
OUT_CSV = sys.argv[2] if len(sys.argv) > 2 else "nrw_b0_subset_v2.csv"
OUT_JSON = sys.argv[3] if len(sys.argv) > 3 else "nrw_b0_subset_v2_meta.json"
CELL = 10_000.0          # 10-km region-growth grid
BLOCK = 2_000.0          # 2-km spatial-block grid
MIN_AREA_HA = 0.10
TARGET_MIN, TARGET_MAX, CAP = 8000, 10_000, 10_000
YEARS = [2019, 2020, 2021, 2022]   # eligibility years (2024 excluded -> holdout)


def neighbors(k):
    x, y = k
    return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0)]


def main():
    df = pd.read_parquet(PARQUET)
    n_rows = len(df)
    n_usable = int(df["ID"].notna().sum())  # P2-1: rows vs usable 2024-anchored

    elig = np.ones(len(df), dtype=bool)
    for y in YEARS:
        elig &= df[f"CODE_{y}"].notna().to_numpy()
    d = df.loc[elig].reset_index(drop=True).copy()

    geoms = from_wkb(np.asarray(d["geometry"].tolist(), dtype=object))
    c = centroid(geoms)
    d["cx"] = get_x(c)
    d["cy"] = get_y(c)
    d["AREA_HA"] = pd.to_numeric(d["AREA_HA"], errors="coerce")
    # min-area filter (P1-1)
    d = d[d["AREA_HA"] >= MIN_AREA_HA].reset_index(drop=True)

    d["gx"] = (d["cx"] // CELL).astype(np.int64)
    d["gy"] = (d["cy"] // CELL).astype(np.int64)
    d["bx"] = (d["cx"] // BLOCK).astype(np.int64)
    d["by"] = (d["cy"] // BLOCK).astype(np.int64)

    cell_count = {}
    for k in zip(d["gx"].tolist(), d["gy"].tolist()):
        cell_count[k] = cell_count.get(k, 0) + 1
    seed = max(cell_count, key=cell_count.get)
    owned = {seed}
    frontier = [n for n in neighbors(seed) if n in cell_count]
    total = cell_count[seed]
    while total < TARGET_MIN and frontier:
        best = max(frontier, key=lambda k: cell_count.get(k, 0))
        frontier.remove(best)
        if best in owned:
            continue
        owned.add(best)
        total += cell_count[best]
        if total >= TARGET_MAX:
            break
        for n in neighbors(best):
            if n in cell_count and n not in owned and n not in frontier:
                frontier.append(n)

    owned_set = set(owned)
    mask = np.array([(int(a), int(b)) in owned_set
                     for a, b in zip(d["gx"].tolist(), d["gy"].tolist())])
    sel = d.loc[mask].copy()
    if len(sel) > CAP:
        # deterministic representative trim by SHA(ID), not by ID (avoids spatial bias)
        sel["_h"] = sel["ID"].astype(str).map(lambda s: hashlib.sha256(s.encode()).hexdigest())
        sel = sel.sort_values("_h").head(CAP).drop(columns=["_h"]).copy()

    # rotation/stable on selected (2019-2022 consecutive transitions)
    pair_stats = {}
    for a, b in [(2019, 2020), (2020, 2021), (2021, 2022)]:
        ca, cb = sel[f"CODE_{a}"], sel[f"CODE_{b}"]
        e = ca.notna() & cb.notna()
        r = e & (ca != cb)
        pair_stats[f"{a}->{b}"] = {"eligible": int(e.sum()), "rotating": int(r.sum()),
                                   "rate": float(r.sum() / e.sum()) if e.sum() else None}

    codes = pd.concat([sel[f"CODE_{y}"] for y in YEARS]).dropna().astype(int)
    top = {int(k): int(v) for k, v in codes.value_counts().head(20).items()}

    # active B0 CSV: 2019-2022 ONLY (2023/2024 are temporal-holdout labels,
    # physically separated so they cannot leak into selection/training).
    out = sel[["ID", "AREA_HA", "CODE_2019", "CODE_2020", "CODE_2021", "CODE_2022",
               "cx", "cy", "bx", "by"]].copy()
    out["ID"] = out["ID"].astype(int)
    out = out.sort_values("ID").reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)

    # sealed holdout labels (2023/2024) in a SEPARATE, training-inaccessible dir
    SEALED_DIR = "_sealed_holdout"
    os.makedirs(SEALED_DIR, exist_ok=True)
    HOLDOUT_CSV = os.path.join(SEALED_DIR,
                               os.path.basename(OUT_CSV).replace(".csv", "_holdout_sealed.csv"))
    hold = sel[["ID", "CODE_2023", "CODE_2024"]].copy()
    hold["ID"] = hold["ID"].astype(int)
    hold = hold.sort_values("ID").reset_index(drop=True)
    hold.to_csv(HOLDOUT_CSV, index=False)

    def _file_sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for ch in iter(lambda: fh.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    subset_id_sha256 = hashlib.sha256(
        (",".join(map(str, out["ID"].tolist()))).encode()).hexdigest()
    subset_csv_sha256 = _file_sha(OUT_CSV)

    n_blocks = out.groupby(["bx", "by"]).ngroups
    meta = {
        "source_parquet": PARQUET, "n_rows": n_rows, "n_usable_2024_anchored": n_usable,
        "eligible_2019_2022_allnonnull": int(len(d)),
        "min_area_ha": MIN_AREA_HA, "selected": int(len(out)),
        "region_10km_cells": len(owned), "n_2km_blocks": int(n_blocks),
        "subset_id_sha256": subset_id_sha256,
        "subset_csv_sha256": subset_csv_sha256,
        "holdout_csv": os.path.basename(HOLDOUT_CSV),
        "holdout_sha256": _file_sha(HOLDOUT_CSV),
        "holdout_note": "Sealed 2023/2024 labels under _sealed_holdout/ (gitignored, "
                        "training-inaccessible). Only the hash is tracked in version control.",
        "pair_stats": pair_stats,
        "distinct_codes_2019_2022": int(codes.nunique()), "top20_codes": top,
        "status": "CANDIDATE (not final until P0-2 geometry resolved)",
        "note": "density-selected; rotation/stable audited, not optimized. "
                "Active CSV carries 2019-2022 only; 2023/2024 are sealed in holdout_csv, "
                "NOT used in eligibility/training (locked temporal holdout).",
    }
    json.dump(meta, open(OUT_JSON, "w"), indent=2)

    print(f"rows={n_rows} usable_2024={n_usable} eligible(2019-22 all-nonnull)={len(d)}")
    print(f"selected={len(out)} region_cells={len(owned)} 2km_blocks={n_blocks}")
    print(f"min_area={MIN_AREA_HA}ha  id_sha256={subset_id_sha256[:16]}... "
          f"csv_sha256={subset_csv_sha256[:16]}...")
    for k, v in pair_stats.items():
        print(f"  {k}: elig={v['eligible']} rot={v['rotating']} rate={v['rate']:.3f}")
    print(f"distinct codes 2019-2022: {codes.nunique()}")
    print(f"saved {OUT_CSV} (active) + {HOLDOUT_CSV} (sealed holdout) + {OUT_JSON}")


if __name__ == "__main__":
    main()
