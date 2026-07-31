#!/usr/bin/env python3
"""Validate and summarize the frozen 2026-07-27 CatCrops matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODELS = ("transformer", "tempcnn", "gru")
HISTORIES = ("current_year", "two_year")
TARGETS = ("exclude_same_id", "all")
SEEDS = (42, 0, 7)
CUTOFFS = (30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364)
REQUIRED_FILES = (
    "_SUCCESS",
    "best.pt",
    "completion.json",
    "config.json",
    "epochs.jsonl",
    "prefix_metrics.json",
    "split_indices.npz",
)
EXPECTED_SPLIT_ARTIFACT_SHA256 = {
    "exclude_same_id": "21afd015307544b6dbd42bc93444b54100f64616d0ee964d8d332b822e9f2904",
    "all": "2d49f2aaf984a404501272c3ea589bb499907356be286c7e00551aab1352590a",
}
EXPECTED_SAMPLES = {
    "train": 129_823,
    "validation": 32_457,
    "target_test": {"exclude_same_id": 158_209, "all": 169_330},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--date-tag", default="20260727")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def assert_finite(value: Any, location: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            assert_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_finite(item, f"{location}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite value at {location}: {value}")


def run_name(model: str, history: str, target: str, seed: int, date_tag: str) -> str:
    return f"catcrops_{model}_{history}_{target}_s2_seed{seed}_{date_tag}"


def mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def validate_run(
    directory: Path,
    *,
    model: str,
    history: str,
    target: str,
    seed: int,
) -> tuple[dict[str, Any], bool]:
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"{directory.name}: missing {missing}")

    config = load_json(directory / "config.json")
    completion = load_json(directory / "completion.json")
    prefix = load_json(directory / "prefix_metrics.json")
    assert_finite(config, f"{directory.name}.config")
    assert_finite(completion, f"{directory.name}.completion")
    assert_finite(prefix, f"{directory.name}.prefix")

    expected_config = {
        "model": model,
        "history": history,
        "target_mode": target,
        "features": "s2",
        "train_prefix": "random_month",
        "seed": seed,
        "epochs": 30,
        "patience": 8,
        "workers": 0,
        "train_samples": EXPECTED_SAMPLES["train"],
        "validation_samples": EXPECTED_SAMPLES["validation"],
        "target_test_samples": EXPECTED_SAMPLES["target_test"][target],
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValueError(
                f"{directory.name}: config {key}={config.get(key)!r}, expected {expected!r}"
            )

    legacy_split_seed = "split_seed" not in config
    legacy_allowed = model == "transformer" and history == "current_year" and target == "exclude_same_id" and seed == 42
    if legacy_split_seed and not legacy_allowed:
        raise ValueError(f"{directory.name}: split_seed is absent outside the audited legacy run")
    if not legacy_split_seed and config["split_seed"] != 42:
        raise ValueError(f"{directory.name}: split_seed is not 42")

    split_artifact_sha = sha256(directory / "split_indices.npz")
    expected_artifact_sha = EXPECTED_SPLIT_ARTIFACT_SHA256[target]
    if split_artifact_sha != expected_artifact_sha:
        raise ValueError(f"{directory.name}: unexpected split artifact SHA-256")
    for source, key in ((config, "split_artifact_sha256"), (completion, "split_artifact_sha256"), (completion, "run_split_artifact_sha256")):
        if source.get(key) != split_artifact_sha:
            raise ValueError(f"{directory.name}: {key} does not match split_indices.npz")
    if config.get("split_sha256") != completion.get("split_sha256"):
        raise ValueError(f"{directory.name}: internal split hash mismatch")
    if sha256(directory / "best.pt") != completion.get("checkpoint_sha256"):
        raise ValueError(f"{directory.name}: checkpoint hash mismatch")

    epochs: list[dict[str, Any]] = []
    with (directory / "epochs.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            assert_finite(item, f"{directory.name}.epochs[{line_number}]")
            epochs.append(item)
    if not epochs or len(epochs) > 30:
        raise ValueError(f"{directory.name}: invalid epoch count {len(epochs)}")
    if [item.get("epoch") for item in epochs] != list(range(1, len(epochs) + 1)):
        raise ValueError(f"{directory.name}: epoch sequence is not contiguous")
    best_epoch = completion.get("best_epoch")
    if not isinstance(best_epoch, int) or not 1 <= best_epoch <= len(epochs):
        raise ValueError(f"{directory.name}: invalid best_epoch {best_epoch!r}")

    expected_cutoff_keys = {str(value) for value in CUTOFFS}
    for split_name, sample_count in (
        ("validation", EXPECTED_SAMPLES["validation"]),
        ("target_test", EXPECTED_SAMPLES["target_test"][target]),
    ):
        split_metrics = prefix.get(split_name, {})
        if set(split_metrics) != expected_cutoff_keys:
            raise ValueError(f"{directory.name}: {split_name} cutoff grid mismatch")
        for cutoff in CUTOFFS:
            metrics = split_metrics[str(cutoff)]
            if metrics.get("cutoff_day") != cutoff or metrics.get("samples") != sample_count:
                raise ValueError(f"{directory.name}: {split_name}/{cutoff} metadata mismatch")
            for metric in ("accuracy", "macro_f1"):
                value = metrics.get(metric)
                if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                    raise ValueError(f"{directory.name}: invalid {split_name}/{cutoff}/{metric}")

    validation_end = prefix["validation"]["364"]
    if not math.isclose(
        validation_end["macro_f1"], completion["best_validation_macro_f1"], rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(f"{directory.name}: best validation macro-F1 mismatch")

    row: dict[str, Any] = {
        "run": directory.name,
        "model": model,
        "history": history,
        "target_mode": target,
        "seed": seed,
        "epochs_run": len(epochs),
        "best_epoch": best_epoch,
        "training_seconds": sum(float(item["seconds"]) for item in epochs),
        "validation_accuracy_day364": validation_end["accuracy"],
        "validation_macro_f1_day364": validation_end["macro_f1"],
        "target_accuracy_day364": prefix["target_test"]["364"]["accuracy"],
        "target_macro_f1_day364": prefix["target_test"]["364"]["macro_f1"],
        "checkpoint_sha256": completion["checkpoint_sha256"],
        "split_sha256": completion["split_sha256"],
        "split_artifact_sha256": split_artifact_sha,
        "success_file_sha256": sha256(directory / "_SUCCESS"),
        "config_file_sha256": sha256(directory / "config.json"),
        "completion_file_sha256": sha256(directory / "completion.json"),
        "epochs_file_sha256": sha256(directory / "epochs.jsonl"),
        "prefix_metrics_file_sha256": sha256(directory / "prefix_metrics.json"),
    }
    for cutoff in CUTOFFS:
        metrics = prefix["target_test"][str(cutoff)]
        row[f"target_accuracy_day{cutoff}"] = metrics["accuracy"]
        row[f"target_macro_f1_day{cutoff}"] = metrics["macro_f1"]
    return row, legacy_split_seed


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["history"], row["target_mode"])].append(row)

    result: list[dict[str, Any]] = []
    metrics = (
        "validation_accuracy_day364",
        "validation_macro_f1_day364",
        "target_accuracy_day364",
        "target_macro_f1_day364",
    ) + tuple(
        f"target_{metric}_day{cutoff}"
        for cutoff in CUTOFFS
        for metric in ("accuracy", "macro_f1")
    )
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda item: SEEDS.index(item["seed"]))
        if len(items) != 3:
            raise ValueError(f"aggregate cell {key} has {len(items)} runs")
        cell: dict[str, Any] = {
            "model": key[0],
            "history": key[1],
            "target_mode": key[2],
            "n_seeds": len(items),
            "seeds": [item["seed"] for item in items],
        }
        for metric in metrics:
            cell[metric] = mean_sd([float(item[metric]) for item in items])
        result.append(cell)
    return result


def matched_contrasts(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    lookup = {
        (row["model"], row["history"], row["target_mode"], row["seed"]): row
        for row in rows
    }
    metrics = ("target_accuracy_day364", "target_macro_f1_day364")
    history_contrasts: list[dict[str, Any]] = []
    for model in MODELS:
        for target in TARGETS:
            item: dict[str, Any] = {"model": model, "target_mode": target, "contrast": "two_year-current_year"}
            for metric in metrics:
                values = [
                    lookup[(model, "two_year", target, seed)][metric]
                    - lookup[(model, "current_year", target, seed)][metric]
                    for seed in SEEDS
                ]
                item[metric] = {**mean_sd(values), "paired_values": values}
            history_contrasts.append(item)

    target_contrasts: list[dict[str, Any]] = []
    for model in MODELS:
        for history in HISTORIES:
            item = {"model": model, "history": history, "contrast": "all-exclude_same_id"}
            for metric in metrics:
                values = [
                    lookup[(model, history, "all", seed)][metric]
                    - lookup[(model, history, "exclude_same_id", seed)][metric]
                    for seed in SEEDS
                ]
                item[metric] = {**mean_sd(values), "paired_values": values}
            target_contrasts.append(item)
    return {"history": history_contrasts, "target_population": target_contrasts}


def main() -> None:
    args = parse_args()
    expected = {
        run_name(model, history, target, seed, args.date_tag)
        for model in MODELS
        for history in HISTORIES
        for target in TARGETS
        for seed in SEEDS
    }
    formal_name = re.compile(
        rf"^catcrops_(?:{'|'.join(MODELS)})_(?:{'|'.join(HISTORIES)})_"
        rf"(?:{'|'.join(TARGETS)})_s2_seed(?:{'|'.join(map(str, SEEDS))})_{re.escape(args.date_tag)}$"
    )
    actual = {
        path.name
        for path in args.root.glob(f"catcrops_*_{args.date_tag}")
        if path.is_dir() and formal_name.fullmatch(path.name)
    }
    if actual != expected:
        raise ValueError(
            f"matrix grid mismatch: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )

    rows: list[dict[str, Any]] = []
    legacy_runs: list[str] = []
    for model in MODELS:
        for history in HISTORIES:
            for target in TARGETS:
                for seed in SEEDS:
                    directory = args.root / run_name(model, history, target, seed, args.date_tag)
                    row, legacy = validate_run(
                        directory, model=model, history=history, target=target, seed=seed
                    )
                    rows.append(row)
                    if legacy:
                        legacy_runs.append(directory.name)

    split_hashes: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_hashes[row["target_mode"]].add(row["split_sha256"])
    if any(len(values) != 1 for values in split_hashes.values()):
        raise ValueError(f"internal split hashes are inconsistent: {split_hashes}")

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "matrix_root": str(args.root.resolve()),
        "date_tag": args.date_tag,
        "verification": {
            "status": "PASS",
            "expected_runs": 36,
            "verified_runs": len(rows),
            "required_files_per_run": list(REQUIRED_FILES),
            "cutoffs": list(CUTOFFS),
            "split_artifact_sha256": EXPECTED_SPLIT_ARTIFACT_SHA256,
            "internal_split_sha256": {
                target: next(iter(values)) for target, values in sorted(split_hashes.items())
            },
            "legacy_split_seed_equivalent_runs": legacy_runs,
        },
        "aggregates": aggregate(rows),
        "matched_contrasts": matched_contrasts(rows),
        "runs": rows,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        json.dumps(
            {
                "status": "PASS",
                "verified_runs": len(rows),
                "output_json": str(args.output_json),
                "output_csv": str(args.output_csv),
                "legacy_split_seed_equivalent_runs": legacy_runs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
