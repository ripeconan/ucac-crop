"""Run the frozen N0-style actionability gate on the SandboxNL S1 smoke."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ptcr.confusion_tree import FlatLabelTree, tree_fingerprint
from ptcr.evaluate_nrw_b0 import SEEDS, evaluate_config
from ptcr.pack_sandboxnl_flevoland import git_commit, sha256_file


def hcat_prefix_length(code: str) -> int:
    return len(str(code).zfill(10).rstrip("0"))


def is_hcat_ancestor(candidate: str, descendant: str) -> bool:
    candidate = str(candidate).zfill(10)
    descendant = str(descendant).zfill(10)
    length = hcat_prefix_length(candidate)
    return length > 0 and descendant[:length] == candidate[:length]


def build_hcat_smoke_hierarchy(codes: list[str], catalog_codes: list[str]) -> FlatLabelTree:
    """Build the complete official HCAT path to every observed class token."""

    codes = [str(code).zfill(10) for code in codes]
    catalog = sorted({str(code).zfill(10) for code in catalog_codes})
    internal = [
        candidate
        for candidate in catalog
        if any(is_hcat_ancestor(candidate, code) for code in codes)
    ]
    internal.sort(key=lambda code: (hcat_prefix_length(code), code))
    n_classes = len(codes)
    n_nodes = 1 + len(internal) + n_classes
    internal_node = {code: 1 + index for index, code in enumerate(internal)}
    leaf_indices = np.arange(1 + len(internal), n_nodes, dtype=np.int32)
    parent = np.full(n_nodes, -1, dtype=np.int32)
    descendants = np.zeros((n_nodes, n_classes), dtype=bool)
    descendants[0] = True
    for code in internal:
        ancestors = [
            candidate
            for candidate in internal
            if hcat_prefix_length(candidate) < hcat_prefix_length(code)
            and is_hcat_ancestor(candidate, code)
        ]
        if ancestors:
            direct = max(ancestors, key=hcat_prefix_length)
            parent[internal_node[code]] = internal_node[direct]
        else:
            parent[internal_node[code]] = 0
        descendants[internal_node[code]] = np.asarray(
            [is_hcat_ancestor(code, observed) for observed in codes]
        )
    for class_index, (code, leaf) in enumerate(zip(codes, leaf_indices, strict=True)):
        ancestors = [candidate for candidate in internal if is_hcat_ancestor(candidate, code)]
        if not ancestors:
            raise AssertionError(f"observed HCAT code has no catalog path: {code}")
        direct = max(ancestors, key=hcat_prefix_length)
        parent[int(leaf)] = internal_node[direct]
        descendants[int(leaf), class_index] = True
    children = [[] for _ in range(n_nodes)]
    for node in range(1, n_nodes):
        children[int(parent[node])].append(node)
    counts = descendants.sum(axis=1).astype(np.float64)
    information = np.zeros(n_nodes, dtype=np.float32)
    nonempty = counts > 0
    information[nonempty] = 1.0 - np.log2(counts[nonempty]) / math.log2(n_classes)
    information[0] = 0.0
    information[leaf_indices] = 1.0
    return FlatLabelTree(
        n_classes=n_classes,
        n_nodes=n_nodes,
        parent=parent,
        children=tuple(tuple(row) for row in children),
        descendants=descendants,
        information_coverage=information,
        leaf_indices=leaf_indices,
    )


def aggregate_verdict(
    rows: dict[int, dict[str, Any]],
    claim_scope: str = (
        "Flevoland engineering smoke only; a PASS promotes national SandboxNL B0 "
        "but is not a paper result or N3 confirmation"
    ),
) -> dict[str, Any]:
    nonzero_safe = all(
        rows[seed]["release_threshold"] > 0
        and rows[seed]["gate"]["pass_G1_G2_G3_G5"]
        for seed in SEEDS
    )
    return {
        "screen_status": "PASS" if nonzero_safe else "FAIL",
        "history_independent_value_3_of_3": all(
            rows[seed]["lambda"]["history_independent_value"] for seed in SEEDS
        ),
        "oracle_positive_3_of_3": all(
            rows[seed]["oracle_deltas"]["aucst_delta"] > 0 for seed in SEEDS
        ),
        "nonzero_safe_release_3_of_3": nonzero_safe,
        "probe_aucst_positive_3_of_3": all(
            rows[seed]["probe_deltas"]["aucst_delta"] > 0 for seed in SEEDS
        ),
        "claim_scope": claim_scope,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    hcat = pd.read_csv(args.hcat, dtype=str)
    hierarchy = build_hcat_smoke_hierarchy(
        metadata["hcat4_codes"], hcat["hcat4_code"].tolist()
    )
    rows = {}
    for seed in SEEDS:
        logits = Path(args.model_root) / f"{args.artifact_prefix}_seed{seed}_prefix_logits.npz"
        print(f"evaluating SandboxNL S1 seed={seed}", flush=True)
        arrays = evaluate_config(
            logits,
            {"packed_sha256": metadata["provenance"]["packed_sha256"]},
            hierarchy,
            torch.device(args.device),
            args.screen_name,
            "s1",
            seed,
            expected_selection_blocks=(
                None if args.expected_selection_blocks == 0 else args.expected_selection_blocks
            ),
            expected_evaluation_blocks=(
                None if args.expected_evaluation_blocks == 0 else args.expected_evaluation_blocks
            ),
        )
        rows[seed] = arrays.result
    verdict = aggregate_verdict(rows, args.claim_scope)
    payload = {
        "schema_version": 1,
        "status": metadata["status"],
        "experiment": args.experiment,
        "verdict": verdict,
        "seeds": {str(seed): rows[seed] for seed in SEEDS},
        "provenance": {
            "metadata": str(Path(args.metadata).resolve()),
            "metadata_sha256": sha256_file(args.metadata),
            "hcat_catalog": str(Path(args.hcat).resolve()),
            "hcat_catalog_sha256": sha256_file(args.hcat),
            "hierarchy": "ROOT -> complete official HCAT ancestor path -> observed HCAT4 token",
            "hierarchy_fingerprint": tree_fingerprint(hierarchy),
            "code_commit": git_commit(),
            "code_sha256": sha256_file(Path(__file__)),
            "evaluation_read_once_per_seed": True,
            "confirmation_data_read": False,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    success = output.with_name("_SUCCESS_actionability")
    success.write_text(json.dumps({"result_sha256": sha256_file(output)}) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return payload


def parser() -> argparse.ArgumentParser:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--model-root", required=True)
    argument_parser.add_argument("--metadata", required=True)
    argument_parser.add_argument("--hcat", required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--artifact-prefix", default="sandboxnl_flevoland_s1")
    argument_parser.add_argument("--screen-name", default="flevoland_smoke")
    argument_parser.add_argument(
        "--experiment", default="SandboxNL Flevoland S1 actionability screen"
    )
    argument_parser.add_argument(
        "--claim-scope",
        default=(
            "Flevoland engineering smoke only; a PASS promotes national SandboxNL B0 "
            "but is not a paper result or N3 confirmation"
        ),
    )
    argument_parser.add_argument("--expected-selection-blocks", type=int, default=0)
    argument_parser.add_argument("--expected-evaluation-blocks", type=int, default=0)
    argument_parser.add_argument("--device", default="cuda")
    return argument_parser


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
