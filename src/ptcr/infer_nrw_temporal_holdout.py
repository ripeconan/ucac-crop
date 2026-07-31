#!/usr/bin/env python3
"""Run a frozen NRW compact GRU on 2024 and append it to the source cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .nrw_b0_utils import sha256_file
from .train_nrw_b0 import CompactGRU, infer


def run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["arm"] != "s2":
        raise AssertionError("Frozen temporal candidate is S2-only")
    packed_npz = np.load(args.holdout_packed, allow_pickle=False)
    packed = {key: packed_npz[key] for key in packed_npz.files}
    if args.known_only:
        if not args.source_meta:
            raise ValueError("--source-meta is required with --known-only")
        meta = json.loads(Path(args.source_meta).read_text(encoding="utf-8"))
        known = {int(code) for code in meta["class_map"]["code_to_index"]}
        keep = np.isin(packed["raw_label_codes"].astype(np.int64), sorted(known))
        packed = {key: value[keep] if getattr(value, "shape", ())[:1] == (len(keep),) else value
                  for key, value in packed.items()}
    features = packed["s2"].astype(np.float32)
    continuous = list(map(int, checkpoint["continuous_indices"]))
    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    features[..., continuous] = (features[..., continuous] - mean[continuous]) / std[continuous]
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    model = CompactGRU(
        int(checkpoint["input_dim"]), int(checkpoint["classes"]),
        int(checkpoint["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    logits = infer(model, features, device)

    source_npz = np.load(args.source_logits, allow_pickle=False)
    source = {key: source_npz[key] for key in source_npz.files}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        logits=np.concatenate([source["logits"].astype(np.float32), logits], axis=0).astype(np.float16),
        labels=np.concatenate([source["labels"], packed["labels"]]),
        previous_labels=np.concatenate([source["previous_labels"], packed["previous_labels"]]),
        parcel_ids=np.concatenate([source["parcel_ids"], packed["ids"]]),
        years=np.concatenate([source["years"], packed["years"]]),
        roles=np.concatenate([source["roles"].astype(str), packed["roles"].astype(str)]),
        blocks=np.concatenate([source["blocks"].astype(str), packed["blocks"].astype(str)]),
    )
    result = {
        "schema_version": 1, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "source_logits": str(args.source_logits),
        "source_logits_sha256": sha256_file(args.source_logits),
        "holdout_packed": str(args.holdout_packed),
        "holdout_packed_sha256": sha256_file(args.holdout_packed),
        "combined_logits": str(output), "combined_logits_sha256": sha256_file(output),
        "n_holdout": len(features), "known_only_sensitivity": bool(args.known_only),
    }
    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--source-logits", required=True)
    ap.add_argument("--holdout-packed", required=True)
    ap.add_argument("--source-meta", default="")
    ap.add_argument("--known-only", action="store_true")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
