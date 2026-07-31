"""A'-LTT-HP: few-shot target-calibrated risk control via Learn-then-Test.

Standard CRC gives only E[risk]<=rho (marginal expected risk); for
P{target risk<=rho}>=1-delta use LTT
(Angelopoulos et al., arXiv:2110.01052). The existing descend-bias family is
NOT per-sample monotone (sequential argmax under the reach mask can change
early cutoff nodes, so L_i(bias) need not be monotone), so we use a LTT
finite-grid: test H_j: R(bias_j) > rho for each candidate, FWER-control
(Bonferroni over the grid) with Hoeffding p-values, certify the safe set,
select max-cal-AUCST within it (LTT's simultaneous certified set permits this
data-driven selection), and evaluate utility on an independent target-test.

Policy and HSC get the SAME K target-cal labels and the SAME LTT protocol
(matched target-calibration budget). This is few-shot target-calibrated risk
control, NOT source-only transport: CRC/LTT still use target labels;
their value is turning a small target-cal budget into a finite-sample risk
certificate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ptcr.hcat import parse_parcel_filename
from ptcr.hsc import HcatHierarchy
from ptcr.models import PrestoCropClassifier
from ptcr.presto_data import PackedPrestoDataset
from ptcr.train_occupancy_policy_presto import (
    MONTH_ENDS,
    N_CUTOFFS,
    OccupancyPolicy,
    PrestoFeatureExtractor,
    _autocast,
    _month_prefix_mask,
    build_lv_region_scenario,
)
from ptcr.tseg import monotone_project_tree, same_tree_hsc_climbing

RHO = 0.10  # target risk level
DELTA = 0.05  # LTT failure probability (P{any false certify} <= delta)


def _parcel_ids_hash(parcel_ids: list[str]) -> str:
    """Return an order-invariant, full SHA-256 hash of parcel identifiers."""
    payload = "\n".join(sorted(parcel_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path, length: int | None = None) -> str:
    """Hash a file without loading a checkpoint-sized payload into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    return value if length is None else value[:length]


def _fixed_random_partition(
    population_idx: np.ndarray, n_cal: int, split_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Partition one explicitly defined population with a reproducible seed."""
    population_idx = np.asarray(population_idx, dtype=np.int64)
    if n_cal <= 0:
        raise ValueError("n_cal must be positive")
    if n_cal >= len(population_idx):
        raise ValueError(
            f"n_cal={n_cal} must be smaller than population size={len(population_idx)}"
        )
    perm = np.random.default_rng(split_seed).permutation(population_idx)
    return perm[:n_cal], perm[n_cal:]


def three_way_partition(
    population_size: int, n_adapt: int, n_cert: int, split_seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split one fixed calibration budget into adaptation and certification."""

    if n_adapt <= 0 or n_cert <= 0:
        raise ValueError("adaptation and certification sizes must be positive")
    calibration, test = _fixed_random_partition(
        np.arange(population_size, dtype=np.int64), n_adapt + n_cert, split_seed
    )
    return calibration[:n_adapt], calibration[n_adapt:], test


def _indices_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def _safe_output_path(run_dir: Path, output_name: str) -> Path:
    """Keep evaluator output inside the run directory under one filename."""
    candidate = Path(output_name)
    if candidate.name != output_name or candidate.is_absolute() or output_name in {"", ".", ".."}:
        raise ValueError("output-name must be a plain filename inside occ-run")
    return run_dir / candidate


def _per_parcel_aucst_wrong(
    hierarchy: HcatHierarchy, traj: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    desc = np.asarray(hierarchy.descendants)
    info = np.asarray(hierarchy.information_coverage)
    n, T = traj.shape
    cspec = np.zeros((n, T), dtype=np.float64)
    wrong = np.zeros((n, T), dtype=np.float64)
    for t in range(T):
        sel = traj[:, t]
        correct = desc[sel, labels]
        cspec[:, t] = correct * info[sel]
        wrong[:, t] = 1.0 - correct
    x = np.array([0, *MONTH_ENDS], dtype=np.float64)
    xw = np.diff(x)
    aucst = np.zeros(n, dtype=np.float64)
    prev = np.zeros(n, dtype=np.float64)
    for t in range(T):
        aucst += xw[t] * (prev + cspec[:, t]) * 0.5
        prev = cspec[:, t]
    return aucst / x[-1], wrong.mean(axis=1)


def _hard_traj(
    plogits: np.ndarray, info: np.ndarray, sub_mask: np.ndarray, bias: float
) -> np.ndarray:
    n, T, _ = plogits.shape
    node = np.zeros(n, dtype=np.int64)
    traj = np.empty((n, T), dtype=np.int32)
    for t in range(T):
        lg = plogits[:, t, :] - bias * info[None, :]
        # A one-hot row times the subtree matrix is exactly row selection.
        # Indexing avoids an O(N*V^2) dense matrix multiplication at every
        # cutoff/candidate and is bit-identical because the one-hot product
        # contains no non-trivial floating-point accumulation.
        reach = sub_mask[node]  # [N,V]
        lg = np.where(reach >= 0.5, lg, -1e9)
        node = lg.argmax(axis=1)
        traj[:, t] = node
    return traj


def _ltt_certify(
    cal_loss_matrix: np.ndarray, rho: float = RHO, delta: float = DELTA
) -> tuple[np.ndarray, np.ndarray]:
    """LTT finite-grid: Hoeffding p-value for H:R(b)>rho, Bonferroni FWER.

    cal_loss_matrix: [B, K] per-parcel loss per candidate. Returns (certified
    [B bool], R_hat [B]). certified[b] True => we claim R(b)<=rho w.p.>=1-delta
    under FWER control.
    """
    B, K = cal_loss_matrix.shape
    R_hat = cal_loss_matrix.mean(axis=1)
    p = np.where(R_hat < rho, np.exp(-2.0 * K * (rho - R_hat) ** 2), 1.0)
    certified = p <= delta / B
    return certified, R_hat


def _ltt_certify_finite_population(
    cal_loss_matrix: np.ndarray,
    population_size: int,
    rho: float = RHO,
    delta: float = DELTA,
) -> tuple[np.ndarray, np.ndarray]:
    """Serfling LTT test for risk on the unsampled deployment remainder.

    The candidate losses are fixed values in [0,1] on a finite population of N
    parcels, and K calibration parcels are sampled uniformly without replacement.
    Under H: R_remainder > rho, the total-population/sample-mean gap is at least
    ((N-K)/N) * (rho-R_hat). Serfling's lower-tail inequality gives the p-values
    below. This avoids treating spatially correlated parcel outcomes as IID; it
    does require the calibration parcels to be a genuine uniform random sample.
    """
    candidates, n_cal = cal_loss_matrix.shape
    if population_size <= n_cal:
        raise ValueError("population_size must exceed the calibration size")
    risk_hat = cal_loss_matrix.mean(axis=1)
    remaining_fraction = (population_size - n_cal) / population_size
    finite_correction = 1.0 - (n_cal - 1) / population_size
    gap = remaining_fraction * np.maximum(rho - risk_hat, 0.0)
    p_values = np.exp(-2.0 * n_cal * gap**2 / finite_correction)
    certified = p_values <= delta / candidates
    return certified, risk_hat


def _select_certified_max_utility(certified: np.ndarray, cal_utility: np.ndarray) -> int | None:
    """Select the best certified candidate, or ROOT fallback when none certify."""
    if not np.any(certified):
        return None
    safe_utility = np.where(certified, cal_utility, -np.inf)
    return int(np.argmax(safe_utility))


def _paired_bootstrap_mean_ci(
    values: np.ndarray, n_bootstrap: int = 2000, seed: int = 1, batch_size: int = 50
) -> tuple[float, float, float]:
    """Paired parcel bootstrap without allocating all B x N indices at once."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("bootstrap values must be a non-empty vector")
    if n_bootstrap <= 0 or batch_size <= 0:
        raise ValueError("bootstrap replicate and batch counts must be positive")
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=np.float64)
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def _evaluate_population(
    *,
    population_mode: str,
    risk_bound: str,
    n_cal: int,
    split_seed: int,
    model_seed: str,
    heldout_region: str,
    heldout_files: Sequence[str],
    source_supported: np.ndarray,
    target_only_hcats: list[str],
    policy_wrong: np.ndarray,
    policy_aucst: np.ndarray,
    policy_grid: np.ndarray,
    hsc_wrong: np.ndarray,
    hsc_aucst: np.ndarray,
    hsc_grid: np.ndarray,
    split_file_hash: str,
    checkpoint_hash: str,
    evaluator_hash: str,
    candidate_cache_hash: str | None,
) -> dict[str, object]:
    """Select, certify, and test both methods on one predefined population."""
    n = len(source_supported)
    if population_mode == "source_supported":
        population_idx = np.flatnonzero(source_supported)
    elif population_mode == "all_target":
        population_idx = np.arange(n, dtype=np.int64)
    else:
        raise ValueError(f"unknown population mode: {population_mode}")
    cal_idx, test_eval_idx = _fixed_random_partition(population_idx, n_cal, split_seed)

    if risk_bound == "iid_hoeffding":
        policy_cert, policy_risk = _ltt_certify(policy_wrong[:, cal_idx])
        hsc_cert, hsc_risk = _ltt_certify(hsc_wrong[:, cal_idx])
    elif risk_bound == "finite_population_serfling_remaining":
        policy_cert, policy_risk = _ltt_certify_finite_population(
            policy_wrong[:, cal_idx], len(population_idx)
        )
        hsc_cert, hsc_risk = _ltt_certify_finite_population(
            hsc_wrong[:, cal_idx], len(population_idx)
        )
    else:
        raise ValueError(f"unknown risk bound: {risk_bound}")
    policy_sel = _select_certified_max_utility(policy_cert, policy_aucst[:, cal_idx].mean(axis=1))
    hsc_sel = _select_certified_max_utility(hsc_cert, hsc_aucst[:, cal_idx].mean(axis=1))

    policy_test_aucst = (
        float(policy_aucst[policy_sel, test_eval_idx].mean()) if policy_sel is not None else 0.0
    )
    policy_test_wrong = (
        float(policy_wrong[policy_sel, test_eval_idx].mean()) if policy_sel is not None else 0.0
    )
    hsc_test_aucst = float(hsc_aucst[hsc_sel, test_eval_idx].mean()) if hsc_sel is not None else 0.0
    hsc_test_wrong = float(hsc_wrong[hsc_sel, test_eval_idx].mean()) if hsc_sel is not None else 0.0

    delta_mean = delta_low = delta_high = None
    if policy_sel is not None and hsc_sel is not None:
        delta_mean, delta_low, delta_high = _paired_bootstrap_mean_ci(
            policy_aucst[policy_sel, test_eval_idx] - hsc_aucst[hsc_sel, test_eval_idx]
        )

    cal_parcel_ids = [heldout_files[i] for i in cal_idx.tolist()]
    test_parcel_ids = [heldout_files[i] for i in test_eval_idx.tolist()]
    result: dict[str, object] = {
        "step": "ap_LTT_HP",
        "region": heldout_region,
        "n_cal": n_cal,
        "n_test_source_supported": int(source_supported[test_eval_idx].sum()),
        "n_test_evaluated": len(test_eval_idx),
        "rho": RHO,
        "delta": DELTA,
        "population": {
            "mode": population_mode,
            "n_target_total": n,
            "n_target_eligible": len(population_idx),
            "n_target_excluded": n - len(population_idx),
            "target_only_hcats": target_only_hcats,
        },
        "provenance": {
            "model_seed": model_seed,
            "split_seed": split_seed,
            "cal_parcel_ids_hash": _parcel_ids_hash(cal_parcel_ids),
            "test_parcel_ids_hash": _parcel_ids_hash(test_parcel_ids),
            "n_cal_parcel_ids": len(cal_parcel_ids),
            "n_test_parcel_ids": len(test_parcel_ids),
            "split_file_hash": split_file_hash,
            "checkpoint_hash": checkpoint_hash,
            "evaluator_source_hash": evaluator_hash,
            "candidate_cache_hash": candidate_cache_hash,
            "split_mode": "random_parcel_development; spatial_robustness_pending",
            "population_mode": population_mode,
        },
        "protocol": {
            "risk_loss": "mean_cutoff_wrong_branch",
            "risk_bound": risk_bound,
            "policy_bias_grid": policy_grid.tolist(),
            "hsc_theta_grid": hsc_grid.tolist(),
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 1,
        },
        "policy": {
            "sel_bias": (
                float(policy_grid[policy_sel]) if policy_sel is not None else "ROOT_fallback"
            ),
            "cal_R": (float(policy_risk[policy_sel]) if policy_sel is not None else None),
            "cal_certified_count": int(policy_cert.sum()),
            "test_aucst": policy_test_aucst,
            "test_wrong": policy_test_wrong,
        },
        "hsc": {
            "sel_theta": float(hsc_grid[hsc_sel]) if hsc_sel is not None else "ROOT_fallback",
            "cal_R": float(hsc_risk[hsc_sel]) if hsc_sel is not None else None,
            "cal_certified_count": int(hsc_cert.sum()),
            "test_aucst": hsc_test_aucst,
            "test_wrong": hsc_test_wrong,
        },
        "delta_aucst_mean": delta_mean,
        "delta_aucst_ci95": [delta_low, delta_high],
        "go_ap": {
            "policy_test_risk_le_rho": (policy_sel is not None and policy_test_wrong <= RHO + 1e-9),
            "delta_aucst_mean_ge_0p01": (delta_mean is not None and delta_mean >= 0.01),
            "delta_aucst_ci_lo_gt_0": delta_low is not None and delta_low > 0,
        },
    }
    return result


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--occ-run", type=Path, required=True)
    parser.add_argument("--region-split-json", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--n-cal", type=int, default=1000)
    parser.add_argument(
        "--seed", type=int, default=0, help="(legacy, unused for split; kept for compat)"
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="FIXED target-cal/test split seed, independent of model seed "
        "(multi-seed variance must reflect only model randomness, not "
        "data-resplit randomness; bootstrap seed is fixed at 1)",
    )
    parser.add_argument(
        "--output-name",
        default="ap_ltt.json",
        help="output json filename (use ap_ltt_fixed_split0.json for the main "
        "fixed-split table; avoids overwriting repeated-split secondary)",
    )
    parser.add_argument(
        "--all-target-output-name",
        default=None,
        help=(
            "optional second output evaluated on all target parcels from the same model inference; "
            "valid when --population=source_supported"
        ),
    )
    parser.add_argument(
        "--candidate-cache-name",
        default=None,
        help=(
            "optional compressed NPZ of per-candidate parcel metrics and coordinates; enables "
            "later finite-population/spatial analyses without another model inference"
        ),
    )
    parser.add_argument(
        "--trajectory-cache-name",
        default=None,
        help=(
            "optional compressed NPZ containing leaf posteriors and every policy candidate's "
            "published-node trajectory; this is the one-pass reusable input for dense HSC, "
            "stopping, temporal-projection, and cutoff-wise failure analyses"
        ),
    )
    parser.add_argument(
        "--trajectory-cache-only",
        action="store_true",
        help="stop after writing --trajectory-cache-name; skip already-cached aggregate tables",
    )
    parser.add_argument(
        "--finite-population-output-name",
        default=None,
        help=(
            "optional source-supported result using a Hoeffding-Serfling certificate for the "
            "unsampled finite-population remainder"
        ),
    )
    parser.add_argument(
        "--model-seed",
        default=None,
        help="model seed for provenance (recorded in json; pass explicitly in rerun)",
    )
    parser.add_argument(
        "--population",
        choices=("source_supported", "all_target"),
        default="source_supported",
        help=(
            "evaluation population; source_supported is the predeclared closed-set benchmark "
            "and all_target is the deployment/open-class sensitivity analysis"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.trajectory_cache_only and args.trajectory_cache_name is None:
        parser.error("--trajectory-cache-only requires --trajectory-cache-name")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    occ_cfg = json.loads((args.occ_run / "config.json").read_text(encoding="utf-8"))
    classes = tuple(occ_cfg["classes"])
    base_cfg = json.loads((args.baseline_run / "config.json").read_text(encoding="utf-8"))
    classifier = PrestoCropClassifier(
        len(classes),
        Path(base_cfg["eurocrops_ssl_source"]),
        Path(base_cfg["eurocropsml_source"]),
        Path(base_cfg["pretrained_weights"]),
        freeze_encoder=False,
    ).to(device)
    ckpt = torch.load(args.occ_run / "best.pt", map_location=device, weights_only=True)
    classifier.load_state_dict(ckpt["classifier"])
    extractor = PrestoFeatureExtractor(classifier).to(device)
    hierarchy = HcatHierarchy.from_classes(classes)
    policy = OccupancyPolicy(hierarchy, int(occ_cfg.get("d_model", 128))).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    extractor.m.eval()

    scenario = build_lv_region_scenario(args.region_split_json, classes)
    ds = PackedPrestoDataset(
        args.packed_root, scenario.heldout_files, classes, Path(base_cfg["presto_cache_root"])
    )
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    info_np = np.asarray(hierarchy.information_coverage, dtype=np.float64)
    sub_np = np.asarray(policy.subtree_mask.cpu(), dtype=np.float64)
    post_ch: list[np.ndarray] = []
    plog_ch: list[np.ndarray] = []
    lab_ch: list[np.ndarray] = []
    center_ch: list[np.ndarray] = []
    for inputs, mask, centers, lbl in loader:
        center_ch.append(centers.numpy().copy())  # dataset returns (latitude, longitude)
        inputs = inputs.to(device)
        mask = mask.to(device)
        centers = centers.to(device)
        pp, pl = [], []
        for t in range(N_CUTOFFS):
            masked = _month_prefix_mask(mask, t)
            with _autocast(device):
                h_t = extractor(inputs, masked, centers)
            pp.append(torch.softmax(policy.leaf_head(h_t).float(), dim=1).cpu().numpy())
            pl.append(policy.publish_logits(h_t).float().cpu().numpy())
        post_ch.append(np.stack(pp, axis=1))
        plog_ch.append(np.stack(pl, axis=1))
        lab_ch.append(lbl.numpy())
    post = np.concatenate(post_ch)  # [N,T,C]
    plog = np.concatenate(plog_ch)  # [N,T,V]
    labels = np.concatenate(lab_ch).astype(np.int64)
    centers_latlon = np.concatenate(center_ch).astype(np.float32)
    n = len(labels)

    # Define the estimand population BEFORE splitting. The earlier evaluator
    # calibrated on all target parcels but evaluated only source-supported
    # parcels, so calibration and test did not estimate the same risk. The
    # closed-set primary now samples both subsets from source-supported parcels;
    # all_target is retained as an explicit deployment/open-class sensitivity.
    source_hcats = {parse_parcel_filename(f).hcat for f in scenario.train_files}
    source_class_idx = [i for i, c in enumerate(classes) if c in source_hcats]
    source_supported = np.isin(labels, source_class_idx)
    target_hcats = {parse_parcel_filename(f).hcat for f in scenario.heldout_files}
    target_only_hcats = sorted(target_hcats - source_hcats)

    # policy candidate grid: bias 0..20
    bias_grid = np.arange(0.0, 21.0, 1.0)
    bp = len(bias_grid)
    pol_wrong = np.zeros((bp, n))
    pol_aucst = np.zeros((bp, n))
    policy_trajectories = (
        np.empty((bp, n, N_CUTOFFS), dtype=np.uint16)
        if args.trajectory_cache_name is not None
        else None
    )
    for j, b in enumerate(bias_grid):
        traj = _hard_traj(plog, info_np, sub_np, float(b))
        if policy_trajectories is not None:
            if int(traj.max(initial=0)) > np.iinfo(np.uint16).max:
                raise ValueError("hierarchy has too many nodes for uint16 trajectory cache")
            policy_trajectories[j] = traj.astype(np.uint16, copy=False)
        a, w = _per_parcel_aucst_wrong(hierarchy, traj, labels)
        pol_aucst[j] = a
        pol_wrong[j] = w

    split_file_hash = _file_sha256(args.region_split_json, 16)
    ckpt_hash = _file_sha256(args.occ_run / "best.pt", 16)
    evaluator_hash = _file_sha256(Path(__file__), 16)
    model_seed = str(args.model_seed if args.model_seed is not None else args.occ_run.name)
    trajectory_cache_hash = None
    if args.trajectory_cache_name is not None:
        trajectory_cache_path = _safe_output_path(args.occ_run, args.trajectory_cache_name)
        trajectory_cache_tmp = trajectory_cache_path.with_name(
            f"{trajectory_cache_path.name}.tmp.npz"
        )
        trajectory_metadata = {
            "format_version": 1,
            "region": scenario.heldout_region,
            "model_seed": model_seed,
            "checkpoint_hash": ckpt_hash,
            "split_file_hash": split_file_hash,
            "evaluator_source_hash": evaluator_hash,
            "centers_order": "latitude_longitude",
            "posterior_dtype": "float32",
            "trajectory_dtype": "uint16",
            "trajectory_axes": "candidate_parcel_cutoff",
            "posterior_axes": "parcel_cutoff_leaf_class",
            "n_cutoffs": N_CUTOFFS,
            "classes": list(classes),
        }
        np.savez_compressed(
            trajectory_cache_tmp,
            leaf_posteriors=post.astype(np.float32, copy=False),
            policy_nodes=policy_trajectories,
            policy_grid=bias_grid,
            labels=labels,
            source_supported=source_supported,
            centers_latlon=centers_latlon,
            parcel_ids=np.asarray(scenario.heldout_files, dtype=str),
            metadata_json=np.asarray(json.dumps(trajectory_metadata)),
        )
        os.replace(trajectory_cache_tmp, trajectory_cache_path)
        trajectory_cache_hash = _file_sha256(trajectory_cache_path, 16)
        print(
            json.dumps(
                {
                    "trajectory_cache": str(trajectory_cache_path),
                    "trajectory_cache_hash": trajectory_cache_hash,
                }
            ),
            flush=True,
        )
    if args.trajectory_cache_only:
        return

    # HSC candidate grid: theta 0.05..0.95
    theta_grid = np.arange(0.05, 1.0, 0.05)
    bt = len(theta_grid)
    hsc_wrong = np.zeros((bt, n))
    hsc_aucst = np.zeros((bt, n))
    for j, th in enumerate(theta_grid):
        nodes = np.stack(
            [same_tree_hsc_climbing(hierarchy, post[:, t, :], float(th)) for t in range(N_CUTOFFS)],
            axis=1,
        )
        traj = monotone_project_tree(hierarchy, nodes)
        a, w = _per_parcel_aucst_wrong(hierarchy, traj, labels)
        hsc_aucst[j] = a
        hsc_wrong[j] = w

    candidate_cache_hash = None
    if args.candidate_cache_name is not None:
        cache_path = _safe_output_path(args.occ_run, args.candidate_cache_name)
        cache_metadata = {
            "region": scenario.heldout_region,
            "model_seed": model_seed,
            "checkpoint_hash": ckpt_hash,
            "split_file_hash": split_file_hash,
            "evaluator_source_hash": evaluator_hash,
            "centers_order": "latitude_longitude",
        }
        np.savez_compressed(
            cache_path,
            policy_wrong=pol_wrong,
            policy_aucst=pol_aucst,
            policy_grid=bias_grid,
            hsc_wrong=hsc_wrong,
            hsc_aucst=hsc_aucst,
            hsc_grid=theta_grid,
            labels=labels,
            source_supported=source_supported,
            centers_latlon=centers_latlon,
            parcel_ids=np.asarray(scenario.heldout_files, dtype=str),
            metadata_json=np.asarray(json.dumps(cache_metadata)),
        )
        candidate_cache_hash = _file_sha256(cache_path, 16)
        print(
            json.dumps(
                {
                    "candidate_cache": str(cache_path),
                    "candidate_cache_hash": candidate_cache_hash,
                }
            ),
            flush=True,
        )
    output_specs = [(args.population, "iid_hoeffding", args.output_name)]
    if args.all_target_output_name is not None:
        if args.population != "source_supported":
            raise ValueError("all-target-output-name requires --population=source_supported")
        if args.all_target_output_name == args.output_name:
            raise ValueError("primary and all-target output names must differ")
        output_specs.append(("all_target", "iid_hoeffding", args.all_target_output_name))
    if args.finite_population_output_name is not None:
        if args.population != "source_supported":
            raise ValueError("finite-population-output-name requires --population=source_supported")
        if args.finite_population_output_name in {
            args.output_name,
            args.all_target_output_name,
        }:
            raise ValueError("finite-population output name must be unique")
        output_specs.append(
            (
                "source_supported",
                "finite_population_serfling_remaining",
                args.finite_population_output_name,
            )
        )

    for population_mode, risk_bound, output_name in output_specs:
        result = _evaluate_population(
            population_mode=population_mode,
            risk_bound=risk_bound,
            n_cal=args.n_cal,
            split_seed=args.split_seed,
            model_seed=model_seed,
            heldout_region=scenario.heldout_region,
            heldout_files=scenario.heldout_files,
            source_supported=source_supported,
            target_only_hcats=target_only_hcats,
            policy_wrong=pol_wrong,
            policy_aucst=pol_aucst,
            policy_grid=bias_grid,
            hsc_wrong=hsc_wrong,
            hsc_aucst=hsc_aucst,
            hsc_grid=theta_grid,
            split_file_hash=split_file_hash,
            checkpoint_hash=ckpt_hash,
            evaluator_hash=evaluator_hash,
            candidate_cache_hash=candidate_cache_hash,
        )
        _safe_output_path(args.occ_run, output_name).write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
