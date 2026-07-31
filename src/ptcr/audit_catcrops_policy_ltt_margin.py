"""Audit how far each CatCrops policy is from offline/prefix LTT certification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_catcrops_occupancy_ltt import _load_source_tree
from ptcr.eval_occupancy_ltt import DELTA, RHO, _fixed_random_partition, _ltt_certify
from ptcr.prefix_ltt_cache import certify_all_prefixes, prefix_loss_matrix


def _risk_cutoff(multiplicity: int, n_cal: int) -> float:
    return float(RHO - np.sqrt(np.log(multiplicity / DELTA) / (2.0 * n_cal)))


def audit_case(
    name: str, logits_dir: Path, cache_path: Path, n_cal: int, split_seed: int
) -> dict[str, Any]:
    _metadata, hierarchy = _load_source_tree(logits_dir)
    with np.load(cache_path, allow_pickle=False) as cache:
        cache_metadata = json.loads(str(cache["metadata_json"].item()))
        nodes = cache["policy_nodes"].astype(np.uint16, copy=False)
        parameters = cache["policy_grid"].astype(np.float64)
        labels = cache["labels"].astype(np.int64)
    if len(parameters) != len(nodes):
        raise ValueError("policy grid and node candidates differ")
    cal_idx, test_idx = _fixed_random_partition(
        np.arange(len(labels), dtype=np.int64), n_cal, split_seed
    )

    correct = np.asarray(hierarchy.descendants)[nodes, labels[None, :, None]]
    wrong = (~correct).mean(axis=2, dtype=np.float32)
    offline_safe, offline_risk = _ltt_certify(wrong[:, cal_idx])
    prefix_loss = prefix_loss_matrix(hierarchy, nodes, labels)
    prefix_safe, _prefix_cells, prefix_risk = certify_all_prefixes(prefix_loss, cal_idx)
    prefix_max = prefix_risk.max(axis=1)
    offline_cutoff = _risk_cutoff(len(nodes), len(cal_idx))
    prefix_cutoff = _risk_cutoff(len(nodes) * nodes.shape[2], len(cal_idx))
    offline_best = int(np.argmin(offline_risk))
    prefix_best = int(np.argmin(prefix_max))
    curves = []
    for index, parameter in enumerate(parameters):
        curves.append(
            {
                "parameter": float(parameter),
                "offline_cal_risk": float(offline_risk[index]),
                "offline_certified": bool(offline_safe[index]),
                "prefix_max_cal_risk": float(prefix_max[index]),
                "prefix_certified": bool(prefix_safe[index]),
            }
        )
    return {
        "name": name,
        "cache": str(cache_path),
        "cache_metadata": cache_metadata,
        "n_cal": len(cal_idx),
        "n_test": len(test_idx),
        "offline": {
            "multiplicity": len(nodes),
            "certification_risk_cutoff": offline_cutoff,
            "certified_candidates": int(offline_safe.sum()),
            "minimum_cal_risk": float(offline_risk[offline_best]),
            "minimum_risk_parameter": float(parameters[offline_best]),
            "minimum_risk_minus_cutoff": float(offline_risk[offline_best] - offline_cutoff),
        },
        "prefix_uniform": {
            "multiplicity": len(nodes) * nodes.shape[2],
            "cell_certification_risk_cutoff": prefix_cutoff,
            "certified_candidates": int(prefix_safe.sum()),
            "minimum_max_prefix_cal_risk": float(prefix_max[prefix_best]),
            "minimum_max_prefix_parameter": float(parameters[prefix_best]),
            "minimum_risk_minus_cutoff": float(prefix_max[prefix_best] - prefix_cutoff),
        },
        "candidate_curve": curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        action="append",
        nargs=3,
        metavar=("NAME", "LOGITS_DIR", "TRAJECTORY_CACHE"),
        required=True,
    )
    parser.add_argument("--n-cal", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        audit_case(name, Path(logits), Path(cache), args.n_cal, args.split_seed)
        for name, logits, cache in args.case
    ]
    result = {
        "audit_status": "PASS",
        "step": "catcrops_policy_ltt_margin_audit",
        "protocol": {
            "n_cal": args.n_cal,
            "split_seed": args.split_seed,
            "rho": RHO,
            "delta": DELTA,
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output)}))


if __name__ == "__main__":
    main()
