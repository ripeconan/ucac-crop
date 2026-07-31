#!/usr/bin/env python3
"""Pack the once-opened 2024 NRW temporal holdout using frozen source metadata."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .nrw_b0_utils import S2_BANDS, sha256_file
from .pack_nrw_b0 import month_cutoff_dates


def frozen_code_index(code: int, class_map: dict[str, Any], tree: dict[str, Any]) -> int:
    """Map a future code without expanding the source-frozen leaf vocabulary."""
    exact = class_map["code_to_index"]
    if str(int(code)) in exact:
        return int(exact[str(int(code))])
    groups = {int(row["code"]): row["group"] for row in tree["leaves"]}
    token = f"OTHER_{groups.get(int(code), 'LEGACY_OTHER')}"
    if token not in class_map["token_to_index"]:
        token = "OTHER_LEGACY_OTHER"
    if token not in class_map["token_to_index"]:
        raise KeyError(f"No frozen OTHER token for unseen code {code}")
    return int(class_map["token_to_index"][token])


def _paths(patterns: list[str]) -> list[Path]:
    paths = sorted({Path(item).resolve() for pattern in patterns for item in glob.glob(pattern)})
    if not paths:
        raise FileNotFoundError(f"No holdout S2 inputs matched {patterns}")
    return paths


def pack(args: argparse.Namespace) -> dict[str, Any]:
    source_npz = np.load(args.source_packed, allow_pickle=False)
    source = {key: source_npz[key] for key in source_npz.files}
    source_meta = json.loads(Path(args.source_meta).read_text(encoding="utf-8"))
    tree = json.loads(Path(args.tree).read_text(encoding="utf-8"))
    sealed = pd.read_csv(args.holdout_labels).set_index("ID")
    paths = _paths(args.s2_patterns)
    if args.target_subset:
        active = pd.read_csv(args.target_subset).sort_values("ID").reset_index(drop=True)
        if args.kind == "core":
            eligible: set[int] = set()
            for path in paths:
                audit = pd.read_parquet(path, columns=["pid", "kind", "area_m2"])
                eligible.update(audit.loc[
                    (audit["kind"] == "core") & (audit["area_m2"] >= 400.0),
                    "pid"].astype(int).unique().tolist())
            active = active[active["ID"].isin(eligible)].reset_index(drop=True)
        ids = active["ID"].to_numpy(dtype=np.int64)
        blocks = np.asarray(
            [f"{int(x)}_{int(y)}" for x, y in zip(active["bx"], active["by"])], dtype="U16")
    else:
        take = source["roles"].astype(str) == "evaluation"
        ids = source["ids"][take].astype(np.int64)
        blocks = source["blocks"][take].astype(str)
        if len(set(blocks.tolist())) != 15:
            raise AssertionError("Temporal holdout must preserve the 15 frozen evaluation blocks")
    if not set(ids.tolist()).issubset(set(sealed.index.astype(int).tolist())):
        raise AssertionError("Holdout labels do not cover every frozen evaluation parcel")

    id_to_row = {int(pid): row for row, pid in enumerate(ids)}
    s2 = np.full((len(ids), 12, 11), np.nan, dtype=np.float32)
    s2[..., 10] = 0.0
    cutoffs = month_cutoff_dates(2024)
    cutoff_to_month = {value: index for index, value in enumerate(cutoffs)}
    inputs, assigned = [], set()
    for path in paths:
        frame = pd.read_parquet(
            path, columns=["pid", "kind", "area_m2", "year", "cutoff"] + S2_BANDS)
        frame = frame[(frame["kind"] == args.kind) & frame["pid"].isin(ids)]
        if args.kind == "core":
            frame = frame[frame["area_m2"] >= 400.0]
        years = set(frame["year"].dropna().astype(int).tolist())
        if years and years != {2024}:
            raise AssertionError(f"Non-2024 rows in {path}: {years}")
        frame = frame[frame["cutoff"].isin(cutoff_to_month)]
        for row in frame.itertuples(index=False):
            key = (int(row.pid), str(row.cutoff))
            if key in assigned:
                raise AssertionError(f"Duplicate holdout row {key}")
            assigned.add(key)
            parcel, month = id_to_row[int(row.pid)], cutoff_to_month[str(row.cutoff)]
            values = np.asarray([getattr(row, band) for band in S2_BANDS], dtype=np.float32)
            s2[parcel, month, :10] = values
            s2[parcel, month, 10] = float(np.isfinite(values).any())
        inputs.append({"path": str(path), "sha256": sha256_file(path), "rows_used": len(frame)})
    expected = {(int(pid), cutoff) for pid in ids for cutoff in cutoffs}
    if assigned != expected:
        raise AssertionError(
            f"Holdout EO keys incomplete: expected={len(expected)} assigned={len(assigned)}")
    missing = np.isnan(s2[..., :10]).all(axis=-1)
    if not np.array_equal(missing, s2[..., 10] == 0):
        raise AssertionError("Holdout S2 presence mask mismatch")

    class_map = source_meta["class_map"]
    label_codes = sealed.loc[ids, "CODE_2024"].astype(int).to_numpy()
    previous_codes = sealed.loc[ids, "CODE_2023"].astype(int).to_numpy()
    labels = np.asarray([frozen_code_index(code, class_map, tree) for code in label_codes], dtype=np.int64)
    previous = np.asarray(
        [frozen_code_index(code, class_map, tree) for code in previous_codes], dtype=np.int64)
    known = {int(code) for code in class_map["code_to_index"]}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, ids=ids, years=np.full(len(ids), 2024, dtype=np.int64),
            roles=np.full(len(ids), args.role, dtype="U16"), blocks=blocks,
            labels=labels, previous_labels=previous, s2=s2,
            raw_label_codes=label_codes, raw_previous_codes=previous_codes)
    os.replace(temporary, output)
    result = {
        "schema_version": 1,
        "scope": args.role,
        "kind": args.kind,
        "rows": len(ids), "blocks": len(set(blocks.tolist())), "cutoffs": cutoffs,
        "source_packed_sha256": sha256_file(args.source_packed),
        "source_meta_sha256": sha256_file(args.source_meta),
        "holdout_labels_sha256": sha256_file(args.holdout_labels),
        "target_subset_sha256": sha256_file(args.target_subset) if args.target_subset else None,
        "tree_sha256": sha256_file(args.tree), "packed_sha256": sha256_file(output),
        "unseen_2024_rows_collapsed": int(sum(int(code) not in known for code in label_codes)),
        "unseen_2023_rows_collapsed": int(sum(int(code) not in known for code in previous_codes)),
        "s2_inputs": inputs,
    }
    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-packed", required=True)
    ap.add_argument("--source-meta", required=True)
    ap.add_argument("--holdout-labels", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--s2-patterns", nargs="+", required=True)
    ap.add_argument("--kind", choices=("full", "core"), required=True)
    ap.add_argument("--target-subset", default="")
    ap.add_argument("--role", default="holdout")
    ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    pack(parser().parse_args())


if __name__ == "__main__":
    main()
