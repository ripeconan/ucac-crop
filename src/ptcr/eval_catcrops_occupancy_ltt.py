"""Target-calibrated CatCrops 2022->2023 pressure test for A2 occupancy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ptcr.catcrops_data import (
    PADDING_DAY,
    PackedCatCropsDataset,
    build_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.confusion_tree import build_confusion_tree, load_tree_artifact, tree_fingerprint
from ptcr.eval_occupancy_ltt import (
    _file_sha256,
    _fixed_random_partition,
    _indices_sha256,
    _paired_bootstrap_mean_ci,
    _parcel_ids_hash,
    _per_parcel_aucst_wrong,
    _safe_output_path,
    three_way_partition,
)
from ptcr.models import build_leaf_model
from ptcr.prefix_ltt_cache import _method as _prefix_method
from ptcr.strong_baselines_cache import (
    DENSE_HSC_GRID,
    _project_and_metrics,
    _selected_result,
    hsc_independent_grid,
)
from ptcr.train_occupancy_policy import (
    MONTH_ENDS,
    OccupancyPolicy,
    TransformerFeatureExtractor,
    _hard_trajectory_from_logits,
)

POLICY_GRID = np.arange(0.0, 21.0, 1.0)
DEFAULT_OUTPUT_NAME = "ap_ltt_catcrops_split0.json"
DEFAULT_CACHE_NAME = "ap_ltt_catcrops_trajectory_split0.npz"


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    shifted = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def _load_source_tree(logits_dir: Path | list[Path]):
    directories = [logits_dir] if isinstance(logits_dir, Path) else list(logits_dir)
    if not directories:
        raise ValueError("at least one source-tree logits directory is required")
    metadata = json.loads((directories[0] / "metadata.json").read_text(encoding="utf-8"))
    labels = np.load(directories[0] / "validation_labels.npy")
    indices = np.load(directories[0] / "validation_indices.npy")
    mean_logits: np.ndarray | None = None
    member_hashes = []
    for directory in directories:
        member_metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if member_metadata["classes"] != metadata["classes"]:
            raise ValueError("source-tree logit caches use different class orders")
        if not np.array_equal(
            np.load(directory / "validation_labels.npy"), labels
        ) or not np.array_equal(np.load(directory / "validation_indices.npy"), indices):
            raise ValueError("source-tree logit caches are not row-aligned")
        logits = np.load(directory / "validation_logits.npy", mmap_mode="r")
        if mean_logits is None:
            mean_logits = np.zeros(logits.shape, dtype=np.float32)
        elif logits.shape != mean_logits.shape:
            raise ValueError("source-tree logit cache shapes differ")
        mean_logits += np.asarray(logits, dtype=np.float32) / len(directories)
        member_hashes.append(member_metadata["checkpoint_sha256"])
    if mean_logits is None:
        raise RuntimeError("failed to load source-tree logits")
    metadata = {
        **metadata,
        "tree_aggregation": (
            "single_backbone" if len(directories) == 1 else "arithmetic_mean_logits"
        ),
        "tree_member_checkpoint_sha256": member_hashes,
    }
    posterior = _softmax(mean_logits)
    tree = build_confusion_tree(posterior, labels, early_fraction=0.5)
    return metadata, tree


def _candidate_metrics(
    hierarchy: Any, trajectories: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    candidates = len(trajectories)
    aucst = np.empty((candidates, len(labels)), dtype=np.float32)
    wrong = np.empty_like(aucst)
    for candidate, trajectory in enumerate(trajectories):
        candidate_aucst, candidate_wrong = _per_parcel_aucst_wrong(hierarchy, trajectory, labels)
        aucst[candidate] = candidate_aucst
        wrong[candidate] = candidate_wrong
    return aucst, wrong


def _offline_method(
    hierarchy: Any,
    trajectories: np.ndarray,
    aucst: np.ndarray,
    wrong: np.ndarray,
    parameters: list[float],
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    labels: np.ndarray,
) -> tuple[dict[str, Any], int | None, np.ndarray]:
    result, selected = _selected_result(
        hierarchy,
        trajectories,
        aucst,
        wrong,
        parameters,
        cal_idx,
        test_idx,
        labels,
    )
    test_values = (
        np.zeros(len(test_idx), dtype=np.float64)
        if selected is None
        else aucst[selected, test_idx].astype(np.float64)
    )
    return result, selected, test_values


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--occ-run", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument(
        "--tree-logits-dir",
        action="append",
        type=Path,
        default=[],
        help="Repeat aligned source-validation caches to reconstruct a common mean-logit tree",
    )
    parser.add_argument(
        "--tree-artifact",
        type=Path,
        help="Frozen target-adaptation tree and posterior transform artifact",
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--n-cal", type=int, default=5000)
    parser.add_argument(
        "--n-adapt",
        type=int,
        default=0,
        help="Disjoint target samples already consumed by tree/posterior adaptation",
    )
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--trajectory-cache-name", default=DEFAULT_CACHE_NAME)
    parser.add_argument(
        "--posterior-temperature",
        type=float,
        default=1.0,
        help=(
            "Fixed source-fitted scalar temperature applied to the frozen leaf "
            "posterior before HSC and policy mass features"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.tree_artifact is not None and args.tree_logits_dir:
        raise ValueError("tree-artifact and tree-logits-dir are mutually exclusive")
    if args.n_adapt and args.tree_artifact is None:
        raise ValueError("n-adapt requires a frozen tree-artifact")
    if not np.isfinite(args.posterior_temperature) or args.posterior_temperature <= 0:
        raise ValueError("posterior-temperature must be finite and positive")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config = json.loads((args.occ_run / "config.json").read_text(encoding="utf-8"))
    if config.get("history") != "current_year" or config.get("target_mode") != "exclude_same_id":
        raise ValueError("CatCrops A2 LTT requires current_year/exclude_same_id")
    if not config.get("freeze_encoder") or int(config.get("imitation_epochs", -1)) != 5:
        raise ValueError("CatCrops A2 LTT requires frozen encoder and five imitation epochs")

    protocol = build_catcrops_protocol(
        args.packed_root,
        validation_fraction=0.2,
        seed=42,
        target_mode="exclude_same_id",
    )
    adaptation_metadata: dict[str, Any] | None = None
    if args.tree_artifact is not None:
        hierarchy, adaptation_metadata = load_tree_artifact(args.tree_artifact)
        source_metadata = {
            "classes": list(protocol.classes),
            "tree_aggregation": "target_adaptation",
            "tree_member_checkpoint_sha256": [adaptation_metadata["source_checkpoint_sha256"]],
        }
        if adaptation_metadata["source_checkpoint_sha256"] != _file_sha256(
            args.baseline_checkpoint
        ):
            raise ValueError("tree artifact was fitted to a different backbone checkpoint")
        posterior_temperature = float(adaptation_metadata["temperature"])
        posterior_logit_bias_np = np.asarray(adaptation_metadata["logit_bias"], dtype=np.float32)
        if int(adaptation_metadata["n_adapt"]) != args.n_adapt:
            raise ValueError("n-adapt differs from the tree artifact")
        if int(adaptation_metadata["n_cert"]) != args.n_cal:
            raise ValueError("n-cal differs from the artifact certification allocation")
        if int(adaptation_metadata["split_seed"]) != args.split_seed:
            raise ValueError("split-seed differs from the tree artifact")
        trained_adaptation = config.get("adaptation_metadata")
        if trained_adaptation is None:
            raise ValueError("occupancy checkpoint was not trained with target adaptation")
        if trained_adaptation["tree_fingerprint"] != tree_fingerprint(hierarchy):
            raise ValueError("occupancy checkpoint and evaluator use different adapted trees")
        if not np.isclose(
            float(config["posterior_temperature"]), posterior_temperature, rtol=0, atol=1e-12
        ) or not np.allclose(
            np.asarray(config["posterior_logit_bias"], dtype=np.float32),
            posterior_logit_bias_np,
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError(
                "occupancy checkpoint and evaluator use different posterior transforms"
            )
    else:
        tree_logits_dirs = args.tree_logits_dir or [args.logits_dir]
        source_metadata, hierarchy = _load_source_tree(tree_logits_dirs)
        posterior_temperature = args.posterior_temperature
        posterior_logit_bias_np = np.zeros(len(protocol.classes), dtype=np.float32)
    if list(protocol.classes) != source_metadata["classes"]:
        raise ValueError("logit class order differs from frozen CatCrops protocol")
    if posterior_logit_bias_np.shape != (len(protocol.classes),):
        raise ValueError("posterior logit bias has the wrong class count")
    posterior_logit_bias = torch.as_tensor(
        posterior_logit_bias_np, dtype=torch.float32, device=device
    )

    dataset = PackedCatCropsDataset(
        args.packed_root,
        protocol.test_indices,
        protocol.classes,
        history="current_year",
        features="s2",
    )
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
        collate_fn=collate_catcrops_sequences,
    )

    leaf_model = build_leaf_model(
        "transformer",
        10,
        len(protocol.classes),
        int(config["d_model"]),
        int(config["layers"]),
        int(config["heads"]),
        int(config["feedforward"]),
        float(config.get("dropout", 0.1)),
        5,
        "fourier",
    ).to(device)
    baseline = torch.load(args.baseline_checkpoint, map_location=device, weights_only=True)
    leaf_model.load_state_dict(baseline["model"])
    policy = OccupancyPolicy(hierarchy, int(config["d_model"])).to(device)
    checkpoint = torch.load(args.occ_run / "best.pt", map_location=device, weights_only=True)
    policy.load_state_dict(checkpoint["policy"])
    leaf_model.load_state_dict(checkpoint["leaf_model"])
    extractor = TransformerFeatureExtractor(leaf_model).to(device)
    policy.eval()
    leaf_model.eval()
    extractor.m.eval()

    post_chunks: list[np.ndarray] = []
    logit_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    for data, dates, labels in loader:
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        post_sequence: list[np.ndarray] = []
        logit_sequence: list[np.ndarray] = []
        for cutoff in MONTH_ENDS:
            valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
            h_t = extractor(data, dates, valid)
            post_sequence.append(
                policy.posterior(h_t, posterior_temperature, posterior_logit_bias).cpu().numpy()
            )
            logit_sequence.append(
                policy.publish_logits(h_t, posterior_temperature, posterior_logit_bias)
                .float()
                .cpu()
                .numpy()
            )
        post_chunks.append(np.stack(post_sequence, axis=1))
        logit_chunks.append(np.stack(logit_sequence, axis=1))
        label_chunks.append(labels.numpy())
    posteriors = np.concatenate(post_chunks).astype(np.float32, copy=False)
    raw_logits = np.concatenate(logit_chunks).astype(np.float32, copy=False)
    labels = np.concatenate(label_chunks).astype(np.int64, copy=False)
    if len(labels) != len(protocol.test_indices):
        raise ValueError("target inference row count differs from frozen split")

    packed_labels = np.load(args.packed_root / "labels.npy", mmap_mode="r")
    raw_target_labels = packed_labels[protocol.test_indices]
    class_to_index = {int(value): index for index, value in enumerate(protocol.classes)}
    expected_labels = np.asarray([class_to_index[int(value)] for value in raw_target_labels])
    if not np.array_equal(labels, expected_labels):
        raise ValueError("target labels differ from packed frozen split order")

    information = np.asarray(hierarchy.information_coverage, dtype=np.float32)
    subtree_mask = policy.subtree_mask.detach().cpu().numpy().astype(np.float32, copy=False)
    policy_nodes = np.stack(
        [
            _hard_trajectory_from_logits(raw_logits, information, subtree_mask, float(bias))
            for bias in POLICY_GRID
        ],
        axis=0,
    ).astype(np.uint16, copy=False)
    policy_aucst, policy_wrong = _candidate_metrics(hierarchy, policy_nodes, labels)

    dense_independent = hsc_independent_grid(hierarchy, posteriors, DENSE_HSC_GRID)
    dense_nodes, dense_aucst, dense_wrong = _project_and_metrics(
        hierarchy, dense_independent, labels
    )

    all_idx = np.arange(len(labels), dtype=np.int64)
    if args.n_adapt:
        adapt_idx, cal_idx, test_idx = three_way_partition(
            len(all_idx), args.n_adapt, args.n_cal, args.split_seed
        )
        if _indices_sha256(adapt_idx) != adaptation_metadata["adapt_indices_sha256"]:
            raise ValueError("adaptation indices differ from the tree artifact")
    else:
        adapt_idx = np.empty(0, dtype=np.int64)
        cal_idx, test_idx = _fixed_random_partition(all_idx, args.n_cal, args.split_seed)
    policy_result, _policy_selected, policy_test_aucst = _offline_method(
        hierarchy,
        policy_nodes,
        policy_aucst,
        policy_wrong,
        POLICY_GRID.tolist(),
        cal_idx,
        test_idx,
        labels,
    )
    dense_result, _dense_selected, dense_test_aucst = _offline_method(
        hierarchy,
        dense_nodes,
        dense_aucst,
        dense_wrong,
        DENSE_HSC_GRID.tolist(),
        cal_idx,
        test_idx,
        labels,
    )
    delta_mean, delta_low, delta_high = _paired_bootstrap_mean_ci(
        policy_test_aucst - dense_test_aucst
    )

    policy_prefix, _policy_prefix_selected, policy_prefix_aucst = _prefix_method(
        hierarchy,
        policy_nodes,
        policy_aucst,
        POLICY_GRID.tolist(),
        labels,
        cal_idx,
        test_idx,
    )
    dense_prefix, _dense_prefix_selected, dense_prefix_aucst = _prefix_method(
        hierarchy,
        dense_nodes,
        dense_aucst,
        DENSE_HSC_GRID.tolist(),
        labels,
        cal_idx,
        test_idx,
    )
    prefix_mean, prefix_low, prefix_high = _paired_bootstrap_mean_ci(
        policy_prefix_aucst - dense_prefix_aucst
    )

    regions = np.load(args.packed_root / "regions.npy", mmap_mode="r")[
        protocol.test_indices
    ].astype(str)
    parcel_ids = np.load(args.packed_root / "parcel_ids.npy", mmap_mode="r")[
        protocol.test_indices
    ].astype(str)
    cluster_ids = np.char.add(np.char.add(regions, "::"), parcel_ids)
    if len(np.unique(cluster_ids)) != len(cluster_ids):
        raise ValueError("CatCrops exclude_same_id target contains duplicate parcel clusters")
    if (
        adaptation_metadata is not None
        and _parcel_ids_hash(cluster_ids[adapt_idx].tolist())
        != adaptation_metadata["adapt_parcel_ids_hash"]
    ):
        raise ValueError("adaptation parcel IDs differ from the tree artifact")

    cache_path = _safe_output_path(args.occ_run, args.trajectory_cache_name)
    cache_tmp = cache_path.with_name(f"{cache_path.name}.tmp.npz")
    cache_metadata = {
        "format_version": 1,
        "dataset": "CatCrops_2022_to_2023",
        "model_seed": args.model_seed,
        "checkpoint_hash": _file_sha256(args.occ_run / "best.pt", 16),
        "baseline_checkpoint_hash": _file_sha256(args.baseline_checkpoint, 16),
        "split_file_hash": _file_sha256(args.split_file, 16),
        "posterior_temperature": posterior_temperature,
        "posterior_logit_bias": posterior_logit_bias_np.tolist(),
        "tree_aggregation": source_metadata["tree_aggregation"],
        "tree_member_checkpoint_sha256": source_metadata["tree_member_checkpoint_sha256"],
        "tree": tree_fingerprint(hierarchy),
    }
    if args.tree_artifact is not None:
        cache_metadata.update(
            {
                "tree_artifact_hash": _file_sha256(args.tree_artifact, 16),
                "adaptation_variant": adaptation_metadata["variant"],
                "adapt_indices_sha256": adaptation_metadata["adapt_indices_sha256"],
            }
        )
    np.savez_compressed(
        cache_tmp,
        leaf_posteriors=posteriors,
        policy_nodes=policy_nodes,
        policy_grid=POLICY_GRID,
        labels=labels,
        regions=regions,
        parcel_ids=parcel_ids,
        metadata_json=np.asarray(json.dumps(cache_metadata)),
    )
    os.replace(cache_tmp, cache_path)

    adapt_ids = cluster_ids[adapt_idx].tolist()
    cal_ids = cluster_ids[cal_idx].tolist()
    test_ids = cluster_ids[test_idx].tolist()
    result = {
        "step": "catcrops_A2_target_calibrated_LTT",
        "dataset": "CatCrops",
        "source_year": 2022,
        "target_year": 2023,
        "history": "current_year",
        "target_mode": "exclude_same_id",
        "model_seed": args.model_seed,
        "n_target": len(labels),
        "n_adapt": len(adapt_idx),
        "n_cal": len(cal_idx),
        "n_test": len(test_idx),
        "protocol": {
            "rho": 0.10,
            "delta": 0.05,
            "split_seed": args.split_seed,
            "risk_unit": "unique_region_parcel_id",
            "risk_loss": "mean_cutoff_wrong_branch",
            "certificate": "iid_Hoeffding_LTT_Bonferroni_separately_per_method",
            "policy_grid": POLICY_GRID.tolist(),
            "dense_hsc_grid": DENSE_HSC_GRID.tolist(),
            "posterior_temperature": posterior_temperature,
            "posterior_logit_bias": posterior_logit_bias_np.tolist(),
            "posterior_temperature_fit": (
                "target_adaptation_scalar_NLL"
                if adaptation_metadata is not None
                else "source_validation_scalar_NLL"
            ),
            "adaptation": (
                adaptation_metadata["variant"] if adaptation_metadata is not None else "none"
            ),
            "scope": "cross_year_target_calibrated_pressure_test_not_historical_year_calibration",
        },
        "provenance": {
            **cache_metadata,
            "trajectory_cache_hash": _file_sha256(cache_path, 16),
            "adapt_parcel_ids_hash": _parcel_ids_hash(adapt_ids),
            "cal_parcel_ids_hash": _parcel_ids_hash(cal_ids),
            "test_parcel_ids_hash": _parcel_ids_hash(test_ids),
        },
        "offline_mean_risk_ltt": {
            "policy": policy_result,
            "dense_hsc": dense_result,
            "policy_minus_dense_hsc": {
                "mean": delta_mean,
                "ci95": [delta_low, delta_high],
            },
        },
        "prefix_uniform_ltt": {
            "policy": policy_prefix,
            "dense_hsc": dense_prefix,
            "policy_minus_dense_hsc": {
                "mean": prefix_mean,
                "ci95": [prefix_low, prefix_high],
            },
        },
    }
    output_path = _safe_output_path(args.occ_run, args.output_name)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
