#!/usr/bin/env python3
"""Corrected audit of the French field-scale S1/S2/L8 dataset for B0.

Two goals:
  1. Reproduce the data-join ARTIFACT: rows with the same (ID_PARCEL, DATE) but
     different CODE_CULTU whose non-label columns are byte-identical (i.e. one
     set of remote-sensing features duplicated under several crop labels).
  2. Recompute rotation stats on the CLEAN label set only: field-years that have
     a unique within-year CODE_CULTU. Multi-label field-years are excluded from
     the main analysis (they are join artifacts, not real double-cropping).

Reads CSVs as raw strings (the files mix ',' and '.' decimals and use ';'), so
all comparisons are string-level and unaffected by locale parsing.

Usage:
  python audit_french_field.py SENSOR_NAME CSV_GLOB
e.g.
  python audit_french_field.py S2 'unpacked/s2_local/20170101_20220101_SENTINEL2/*.csv'
"""
from __future__ import annotations
import sys
import glob
import json
from collections import defaultdict

import pandas as pd

LABEL_COLS = {"CODE_CULTU", "LIBELLE", "LIBELLE_EN"}


def load(glob_pat: str) -> pd.DataFrame:
    files = sorted(glob.glob(glob_pat))
    if not files:
        raise SystemExit(f"no files matched: {glob_pat}")
    frames = []
    for f in files:
        d = pd.read_csv(f, sep=";", dtype=str, keep_default_na=False)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["YEAR"] = df["DATE"].str[:4]
    feat_cols = [c for c in df.columns if c not in LABEL_COLS]
    df["_FEAT"] = df[feat_cols].agg("\x1f".join, axis=1)
    return df


def audit(name: str, df: pd.DataFrame) -> dict:
    n_rows = len(df)
    n_fielddays = df.groupby(["ID_PARCEL", "DATE"]).ngroups

    # --- field-year label uniqueness ---
    fy_codes = df.groupby(["ID_PARCEL", "YEAR"])["CODE_CULTU"].apply(
        lambda s: tuple(sorted(set(s)))
    )
    n_fy = len(fy_codes)
    fy_unique_mask = fy_codes.apply(lambda t: len(t) == 1)
    n_fy_unique = int(fy_unique_mask.sum())
    n_fy_multi = n_fy - n_fy_unique

    # --- ARTIFACT: same (field, date), >1 CODE_CULTU, identical non-label cols ---
    same_day_groups = 0
    same_day_rows = 0
    artifact_groups = 0
    artifact_rows = 0
    for (_pid, _date), g in df.groupby(["ID_PARCEL", "DATE"]):
        if g["CODE_CULTU"].nunique() > 1:
            same_day_groups += 1
            same_day_rows += len(g)
            if g["_FEAT"].nunique() == 1:
                artifact_groups += 1
                artifact_rows += len(g)

    # --- CLEAN analysis: unique-label field-years only ---
    clean_fy = fy_codes[fy_unique_mask].apply(lambda t: t[0])  # (field,year)->code
    field_years = defaultdict(dict)
    for (pid, yr), code in clean_fy.items():
        field_years[pid][int(yr)] = code

    n_clean_fy = int(len(clean_fy))
    fields_ge2_consec = 0
    consec_pairs = 0
    rotating_pairs = 0
    rotating_fields = 0
    for pid, ym in field_years.items():
        yrs = sorted(ym)
        # consecutive pairs
        pairs = [(y, y + 1) for y in yrs if (y + 1) in ym]
        if pairs:
            fields_ge2_consec += 1
        rotated_field = False
        for a, b in pairs:
            consec_pairs += 1
            if ym[a] != ym[b]:
                rotating_pairs += 1
                rotated_field = True
        if rotated_field:
            rotating_fields += 1

    out = {
        "sensor": name,
        "rows": n_rows,
        "field_days": n_fielddays,
        "field_years_total": n_fy,
        "field_years_unique_label": n_fy_unique,
        "field_years_multi_label": n_fy_multi,
        "artifact": {
            "same_day_multi_label_groups": same_day_groups,
            "same_day_multi_label_rows": same_day_rows,
            "identical_feature_groups": artifact_groups,
            "identical_feature_rows": artifact_rows,
            "artifact_frac_of_multilabel_rows": round(
                artifact_rows / same_day_rows, 4
            ) if same_day_rows else None,
        },
        "clean": {
            "clean_field_years": n_clean_fy,
            "fields_with_ge2_consec_clean_years": fields_ge2_consec,
            "consecutive_year_pairs": consec_pairs,
            "rotating_pairs": rotating_pairs,
            "rotating_pair_rate": round(rotating_pairs / consec_pairs, 4)
            if consec_pairs
            else None,
            "rotating_fields": rotating_fields,
            "rotating_field_rate": round(rotating_fields / fields_ge2_consec, 4)
            if fields_ge2_consec
            else None,
        },
    }
    return out


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    name, pat = sys.argv[1], sys.argv[2]
    df = load(pat)
    res = audit(name, df)
    print(json.dumps(res, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
