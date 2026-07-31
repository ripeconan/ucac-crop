#!/usr/bin/env python3
"""Build and audit a frozen equal-probability SandboxNL posterior ensemble.

The three member caches must have exactly the same non-logit arrays.  Averaged
probabilities are stored as log-probabilities so the historical loader's
softmax reconstructs the ensemble without a new data path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ptcr.evaluate_nrw_b0 import evaluate_config, softmax
from ptcr.evaluate_sandboxnl_smoke_actionability import build_hcat_smoke_hierarchy
from ptcr.export_catcrops_hazard_logits import sha256_file


MEMBERS = (0, 7, 42)


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        return {key: np.asarray(cache[key]) for key in cache.files}


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--hcat", type=Path, required=True)
    parser.add_argument("--member-gate", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-gate", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--artifact-prefix", default="sandboxnl_11prov_s1")
    parser.add_argument("--ensemble-seed", type=int, default=99)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    member_paths = [
        args.model_root / f"{args.artifact_prefix}_seed{seed}_prefix_logits.npz"
        for seed in MEMBERS
    ]
    member_hashes = {str(seed): sha256_file(path) for seed, path in zip(MEMBERS, member_paths)}
    reference = _arrays(member_paths[0])
    if "logits" not in reference:
        raise KeyError("member cache has no logits")
    probability_sum = softmax(reference["logits"].astype(np.float32)).astype(np.float64)
    for path in member_paths[1:]:
        current = _arrays(path)
        if set(current) != set(reference):
            raise ValueError(f"member cache keys differ: {path}")
        for key in reference:
            if key != "logits" and not np.array_equal(reference[key], current[key]):
                raise ValueError(f"member cache metadata differ for {key}: {path}")
        probability_sum += softmax(current["logits"].astype(np.float32))
    probability = np.maximum(probability_sum / len(MEMBERS), np.finfo(np.float32).tiny)
    reference["logits"] = np.log(probability).astype(np.float32)
    _atomic_npz(args.output_cache, reference)

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    catalog = pd.read_csv(args.hcat, dtype=str)
    hierarchy = build_hcat_smoke_hierarchy(
        metadata["hcat4_codes"], catalog["hcat4_code"].tolist()
    )
    audited = evaluate_config(
        args.output_cache,
        {"packed_sha256": metadata["provenance"]["packed_sha256"]},
        hierarchy,
        torch.device(args.device),
        "sandboxnl_11prov_s1",
        "equal_probability_ensemble",
        args.ensemble_seed,
        expected_selection_blocks=None,
        expected_evaluation_blocks=None,
    ).result
    gate = json.loads(args.member_gate.read_text(encoding="utf-8"))
    gate.setdefault("seeds", {})[str(args.ensemble_seed)] = audited
    gate["ensemble_extension"] = {
        "kind": "equal_probability_mean",
        "members": list(MEMBERS),
        "member_logits_sha256": member_hashes,
        "ensemble_cache": str(args.output_cache),
        "ensemble_cache_sha256": sha256_file(args.output_cache),
        "retrospective_development_only": True,
    }
    args.output_gate.parent.mkdir(parents=True, exist_ok=True)
    temporary_gate = args.output_gate.with_suffix(args.output_gate.suffix + ".tmp")
    temporary_gate.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_gate, args.output_gate)

    manifest = {
        "schema_version": 1,
        "experiment": "SandboxNL equal-probability posterior ensemble",
        "members": list(MEMBERS),
        "member_logits_sha256": member_hashes,
        "ensemble_cache": str(args.output_cache),
        "ensemble_cache_sha256": sha256_file(args.output_cache),
        "ensemble_gate": str(args.output_gate),
        "ensemble_gate_sha256": sha256_file(args.output_gate),
        "non_logit_array_identity_verified": True,
        "probability_mean_sha256": hashlib.sha256(
            probability.astype(np.float32).tobytes()
        ).hexdigest(),
        "retrospective_development_only": True,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = args.output_manifest.with_suffix(args.output_manifest.suffix + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, args.output_manifest)
    print(json.dumps({"ensemble": audited, "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
