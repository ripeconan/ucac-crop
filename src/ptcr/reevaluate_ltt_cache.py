"""Re-evaluate cached A'-LTT candidate metrics without model inference."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ptcr.eval_occupancy_ltt import _evaluate_population, _file_sha256, _safe_output_path
from ptcr.summarize_ltt_fixed import (
    audit_results,
    render_markdown,
    summarize_rows,
    write_outputs,
)

DEFAULT_CACHE_NAME = "ap_ltt_candidate_metrics_split0.npz"
DEFAULT_SOURCE_NAME = "ap_ltt_fixed_split0.json"
DEFAULT_OUTPUT_NAME = "ap_ltt_finite_population_split0.json"


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def reevaluate_cache(
    cache_path: Path,
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
    output_name: str = DEFAULT_OUTPUT_NAME,
) -> Path:
    """Create one finite-population result from cached per-candidate arrays."""
    source_path = cache_path.parent / source_name
    source = _load_json(source_path)
    source_provenance = source.get("provenance")
    population = source.get("population")
    if not isinstance(source_provenance, dict) or not isinstance(population, dict):
        raise TypeError(f"source result lacks provenance/population: {source_path}")
    if population.get("mode") != "source_supported":
        raise ValueError(f"source result is not source_supported: {source_path}")

    with np.load(cache_path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        region = str(source["region"])
        model_seed = str(source_provenance["model_seed"])
        if metadata.get("region") != region or str(metadata.get("model_seed")) != model_seed:
            raise ValueError(f"cache/source region or model-seed mismatch: {cache_path}")
        if metadata.get("checkpoint_hash") != source_provenance.get("checkpoint_hash"):
            raise ValueError(f"cache/source checkpoint mismatch: {cache_path}")
        if metadata.get("split_file_hash") != source_provenance.get("split_file_hash"):
            raise ValueError(f"cache/source split mismatch: {cache_path}")

        parcel_ids = cache["parcel_ids"].astype(str).tolist()
        source_supported = cache["source_supported"].astype(bool)
        n = len(parcel_ids)
        expected_shapes = {
            "policy_wrong": (21, n),
            "policy_aucst": (21, n),
            "hsc_wrong": (19, n),
            "hsc_aucst": (19, n),
            "centers_latlon": (n, 2),
            "labels": (n,),
            "source_supported": (n,),
        }
        for field, expected in expected_shapes.items():
            if cache[field].shape != expected:
                raise ValueError(
                    f"{cache_path}: {field} shape={cache[field].shape}, expected={expected}"
                )

        result = _evaluate_population(
            population_mode="source_supported",
            risk_bound="finite_population_serfling_remaining",
            n_cal=int(source["n_cal"]),
            split_seed=int(source_provenance["split_seed"]),
            model_seed=model_seed,
            heldout_region=region,
            heldout_files=parcel_ids,
            source_supported=source_supported,
            target_only_hcats=list(population.get("target_only_hcats", [])),
            policy_wrong=cache["policy_wrong"],
            policy_aucst=cache["policy_aucst"],
            policy_grid=cache["policy_grid"],
            hsc_wrong=cache["hsc_wrong"],
            hsc_aucst=cache["hsc_aucst"],
            hsc_grid=cache["hsc_grid"],
            split_file_hash=str(source_provenance["split_file_hash"]),
            checkpoint_hash=str(source_provenance["checkpoint_hash"]),
            evaluator_hash=_file_sha256(Path(__file__).with_name("eval_occupancy_ltt.py"), 16),
            candidate_cache_hash=_file_sha256(cache_path, 16),
        )

    output_path = _safe_output_path(cache_path.parent, output_name)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--cache-name", default=DEFAULT_CACHE_NAME)
    parser.add_argument("--source-name", default=DEFAULT_SOURCE_NAME)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    cache_paths = sorted(args.runs_root.rglob(args.cache_name))
    if len(cache_paths) != 27:
        raise ValueError(f"expected 27 candidate caches, found {len(cache_paths)}")

    output_paths: list[Path] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                reevaluate_cache,
                path,
                source_name=args.source_name,
                output_name=args.output_name,
            ): path
            for path in cache_paths
        }
        for future in as_completed(futures):
            output_path = future.result()
            output_paths.append(output_path)
            print(f"FINITE_POPULATION_DONE {output_path.parent.name}", flush=True)

    rows = audit_results(
        output_paths,
        risk_bound="finite_population_serfling_remaining",
    )
    summary = summarize_rows(rows)
    write_outputs(summary, args.output_json, args.output_csv)
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(render_markdown(summary), encoding="utf-8")
    print("FINITE_POPULATION_CACHE_AUDIT_PASS results=27", flush=True)


if __name__ == "__main__":
    main()
