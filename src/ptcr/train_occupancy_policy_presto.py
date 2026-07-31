"""Route D occupancy (Presto backend), EuroCropsML LV 域内 NUTS3 group-held-out.

Adapts train_occupancy_policy.py (CatCrops) to the EuroCropsML Presto backend
for the A-path positive-method rescue:

* PrestoFeatureExtractor returns the encoder's 128-dim feature (before the
  linear head), so the policy scorer reads the same representation HSC does.
* month-prefix cutoffs: months strictly after ``cutoff_month`` are masked
  (Presto's 12x17 monthly input); the trajectory publishes one node per month.
* HcatHierarchy (closed-79 HCAT taxonomy) replaces the CatCrops FlatLabelTree;
  OccupancyPolicy is unchanged (it only consumes parent/descendants/info).
* LV in-domain NUTS3 group-held-out: one region is held out entirely as the
  spatial-extrapolation target; the remaining regions' parcels split into
  train (policy) / cal (hsc_theta + bias selection). held-out never touches
  theta/bias/checkpoint selection.
* E0: Presto encoder + head frozen, posterior fixed; imitation (HSC climbing
  teacher) -> decision (-AUCST + risk Lagrangian).
* `_eval_hard` explicitly sets encoder/head/policy to
  eval mode; bias sweep extends toward the ROOT endpoint.

HSC baseline uses the SAME tseg pipeline as CatCrops (same_tree_hsc_climbing +
monotone_project_tree + hierarchical_trajectory_metrics), which already accepts
HcatHierarchy, so the comparison is apples-to-apples.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ptcr.hcat import parse_parcel_filename
from ptcr.hsc import HcatHierarchy
from ptcr.models import PrestoCropClassifier
from ptcr.packed_data import load_split
from ptcr.presto_data import MONTH_ENDS as _PRESTO_MONTH_ENDS, PackedPrestoDataset
from ptcr.tseg import (
    hierarchical_trajectory_metrics,
    monotone_project_tree,
    same_tree_hsc_climbing,
)

MONTH_ENDS = tuple(int(x) for x in _PRESTO_MONTH_ENDS)  # 12 month-end days
N_CUTOFFS = len(MONTH_ENDS)
RISK_TARGET = 0.10


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _month_prefix_mask(mask: torch.Tensor, cutoff_month: int) -> torch.Tensor:
    """mask: [N, 12, 17] bool (True = padded). Hide months > cutoff_month."""
    out = mask.clone()
    if cutoff_month + 1 < out.shape[1]:
        out[:, cutoff_month + 1:] = True
    return out


class PrestoFeatureExtractor(nn.Module):
    """Return the Presto encoder's 128-dim feature (before the linear head).

    The encoder is held in eval mode with no grad so E0's posterior/mass/
    is_on_path signals are the FIXED baseline readouts that produce the HSC
    reference with a fixed posterior and feature representation.
    """

    def __init__(self, classifier: PrestoCropClassifier) -> None:
        super().__init__()
        self.m = classifier
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.m.eval()

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        m = self.m
        dynamic_world = torch.full(
            inputs.shape[:2], 9, dtype=torch.long, device=inputs.device
        )
        encoded = m.encoder(
            x=inputs,
            dynamic_world=dynamic_world,
            latlons=centers,
            mask=mask,
            month=0,
            eval_task=True,
        )
        return encoded  # [N, 128]


class OccupancyPolicy(nn.Module):
    """Monotone-publish occupancy over the tree (Presto-backend rollout).

    Identical scorer to train_occupancy_policy.py; only the rollout /
    hard_trajectory feature signature changes (monthly Presto prefix instead
    of CatCrops irregular valid mask).
    """

    def __init__(self, hierarchy: HcatHierarchy, d_model: int, d_hidden: int = 128) -> None:
        super().__init__()
        parent = np.asarray(hierarchy.parent, dtype=np.int64)
        self.V = len(parent)
        is_anc = np.eye(self.V, dtype=bool)
        for v in range(self.V):
            cur = v
            while cur > 0:
                cur = int(parent[cur])
                is_anc[cur, v] = True
        self.register_buffer("subtree_mask", torch.from_numpy(is_anc.astype(np.float32)))
        self.register_buffer(
            "descendants", torch.from_numpy(np.asarray(hierarchy.descendants, dtype=np.float32))
        )
        self.register_buffer(
            "info", torch.from_numpy(np.asarray(hierarchy.information_coverage, dtype=np.float32))
        )
        self.d_model = d_model
        self.node_emb = nn.Embedding(self.V, d_hidden)
        self.publish_net = nn.Sequential(
            nn.Linear(d_model + d_hidden + 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        self.descend_bias = nn.Parameter(torch.zeros(1))
        n_classes = int(np.asarray(hierarchy.descendants).shape[1])
        self.leaf_head = nn.Linear(d_model, n_classes)

    def publish_logits(self, h_t: torch.Tensor) -> torch.Tensor:
        n = h_t.shape[0]
        posterior = torch.softmax(self.leaf_head(h_t).float(), dim=1)  # [N, C]
        mass = posterior @ self.descendants.T  # [N, V]
        argmax_leaf = posterior.argmax(dim=1)  # [N]
        is_on_path = self.descendants[:, argmax_leaf].T  # [N, V]
        path_input = is_on_path.unsqueeze(-1)
        mass_input = mass.unsqueeze(-1)
        node = self.node_emb.weight.unsqueeze(0).expand(n, -1, -1)
        rep = h_t.unsqueeze(1).expand(-1, self.V, -1)
        x = torch.cat([rep, node, mass_input, path_input], dim=-1)
        return self.publish_net(x).squeeze(-1)  # [N, V]

    def rollout(
        self, extractor: PrestoFeatureExtractor, inputs: torch.Tensor, mask: torch.Tensor,
        centers: torch.Tensor, labels: torch.Tensor, temperature: float, descend_bias: float,
    ) -> dict[str, torch.Tensor]:
        n = inputs.shape[0]
        device = inputs.device
        q = torch.zeros(n, self.V, device=device)
        q[:, 0] = 1.0  # root
        info = self.info
        correct_vy = self.descendants[:, labels].T  # [N, V]
        soft_risk_sum = torch.zeros(n, device=device)
        leaf_ce = torch.zeros(n, device=device)
        correct_info_seq: list[torch.Tensor] = []
        posterior_seq: list[torch.Tensor] = []
        raw_logits_seq: list[torch.Tensor] = []
        for t in range(N_CUTOFFS):
            masked = _month_prefix_mask(mask, t)
            with _autocast(device):
                h_t = extractor(inputs, masked, centers)
            posterior = torch.softmax(self.leaf_head(h_t).float(), dim=1)
            raw_logits = self.publish_logits(h_t)
            logits = raw_logits / max(temperature, 1e-3)
            if descend_bias != 0.0:
                logits = logits - descend_bias * info[None, :]
            reach = q @ self.subtree_mask  # [N, V]
            logits = logits + torch.log(reach.clamp_min(1e-12))
            q = torch.softmax(logits.float(), dim=1)
            correct_info_t = (q * correct_vy * info[None, :]).sum(1)
            wrong_t = (q * (1.0 - correct_vy)).sum(1)
            correct_info_seq.append(correct_info_t)
            soft_risk_sum = soft_risk_sum + wrong_t
            leaf_logits = self.leaf_head(h_t)
            leaf_ce = leaf_ce + nn.functional.cross_entropy(leaf_logits, labels, reduction="none")
            posterior_seq.append(posterior.detach())
            raw_logits_seq.append(raw_logits)
        x_w = torch.tensor(
            np.diff(np.array([0, *MONTH_ENDS], dtype=np.float64)).astype(np.float32),
            device=device,
        )
        seq = torch.stack(correct_info_seq, dim=1)
        soft_aucst = torch.zeros(n, device=device)
        prev = torch.zeros(n, device=device)
        for t in range(N_CUTOFFS):
            soft_aucst = soft_aucst + x_w[t] * (prev + seq[:, t]) * 0.5
            prev = seq[:, t]
        soft_aucst = soft_aucst / float(MONTH_ENDS[-1])
        soft_risk = soft_risk_sum / N_CUTOFFS
        leaf_ce = leaf_ce / N_CUTOFFS
        return {"soft_aucst": soft_aucst, "soft_risk": soft_risk, "leaf_ce": leaf_ce,
                "posterior_seq": posterior_seq, "raw_logits_seq": raw_logits_seq}

    def hard_trajectory(
        self, extractor: PrestoFeatureExtractor, inputs: torch.Tensor, mask: torch.Tensor,
        centers: torch.Tensor, descend_bias: float,
    ) -> np.ndarray:
        n = inputs.shape[0]
        device = inputs.device
        node = torch.zeros(n, dtype=torch.long, device=device)
        traj = np.empty((n, N_CUTOFFS), dtype=np.int32)
        eye = torch.eye(self.V, device=device)
        with torch.no_grad():
            for t in range(N_CUTOFFS):
                masked = _month_prefix_mask(mask, t)
                with _autocast(device):
                    h_t = extractor(inputs, masked, centers)
                logits = self.publish_logits(h_t)
                if descend_bias != 0.0:
                    logits = logits - descend_bias * self.info[None, :]
                reach = eye[node] @ self.subtree_mask
                logits = logits.masked_fill(reach < 0.5, torch.finfo(logits.dtype).min)
                node = logits.argmax(1)
                traj[:, t] = node.cpu().numpy()
        return traj


def _trajectory_aucst(hierarchy: HcatHierarchy, traj: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    desc = np.asarray(hierarchy.descendants)
    info = np.asarray(hierarchy.information_coverage)
    correct_specificity: list[float] = []
    wrongs: list[float] = []
    for t in range(traj.shape[1]):
        sel = traj[:, t]
        correct = desc[sel, labels]
        score = float((correct * info[sel]).mean())
        correct_specificity.append(score)
        wrongs.append(float((1 - correct).mean()))
    x = np.array([0, *MONTH_ENDS], dtype=np.float64)
    y = np.array([0.0, *correct_specificity], dtype=np.float64)
    aucst = float(np.trapezoid(y, x) / x[-1])
    mean_wrong = float(np.mean(wrongs))
    mean_final_info = float((desc[traj[:, -1], labels] * info[traj[:, -1]]).mean())
    return aucst, mean_wrong, mean_final_info


@torch.no_grad()
def _encoder_posterior_presto(
    classifier: PrestoCropClassifier, loader: DataLoader, num_classes: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    posts: list[np.ndarray] = []
    labels_acc: list[np.ndarray] = []
    classifier.eval()
    for inputs, mask, centers, lbl in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        per_cutoff = []
        for t in range(N_CUTOFFS):
            masked = _month_prefix_mask(mask, t)
            with _autocast(device):
                logits = classifier(inputs, masked, centers)
            per_cutoff.append(torch.softmax(logits.float(), dim=1))
        posts.append(torch.stack(per_cutoff, dim=1).cpu().numpy())
        labels_acc.append(lbl.numpy())
    return np.concatenate(posts, axis=0), np.concatenate(labels_acc, axis=0)


@dataclass(frozen=True)
class LVRegionScenario:
    name: str
    train_files: list[str]
    cal_files: list[str]
    heldout_files: list[str]
    classes: tuple[str, ...]
    heldout_region: str


def build_lv_region_scenario(
    region_split_json: Path, classes: tuple[str, ...],
) -> LVRegionScenario:
    """Read the pre-built region-filtered split JSON.

    The json encodes the official latvia_vs_estonia pretrain train/val with the
    held-out NUTS3 region (LV007) excluded from train/val and pooled into test.
    This preserves the official ~80/20 parcel split with NUTS3 group exclusion
    applied on top, instead of re-random-splitting train/cal (which would let
    same-parcel derivatives cross sets). held-out parcels never enter
    theta/bias/checkpoint selection.
    """
    payload = json.loads(region_split_json.read_text(encoding="utf-8"))
    class_set = set(classes)
    train = [f for f in payload["train"] if parse_parcel_filename(f).hcat in class_set]
    cal = [f for f in payload["val"] if parse_parcel_filename(f).hcat in class_set]
    heldout = [f for f in payload["test"] if parse_parcel_filename(f).hcat in class_set]
    if not heldout:
        raise ValueError("region split json has 0 held-out test parcels")
    region = parse_parcel_filename(heldout[0]).nuts3
    return LVRegionScenario("lv_region_heldout", train, cal, heldout, classes, region)


@torch.no_grad()
def _publish_logits_sequence(
    policy: OccupancyPolicy, extractor: PrestoFeatureExtractor, loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray]:
    """Cache publish_logits(h_t) per cutoff for all samples (bias-independent).

    The bias sweep only changes ``logits - bias*info`` followed by an argmax, so
    the encoder + scorer outputs are computed once per cutoff and reused across
    all biases (this is what makes a 16-bias sweep ~16x cheaper than re-running
    hard_trajectory per bias).
    """
    extractor.m.eval()
    policy.eval()
    chunks: list[torch.Tensor] = []
    labels_acc: list[np.ndarray] = []
    for inputs, mask, centers, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        per_t = []
        for t in range(N_CUTOFFS):
            masked = _month_prefix_mask(mask, t)
            with _autocast(device):
                h_t = extractor(inputs, masked, centers)
            per_t.append(policy.publish_logits(h_t).float())  # [B, V]
        chunks.append(torch.stack(per_t, dim=1))  # [B, T, V]
        labels_acc.append(labels.numpy())
    logits_seq = torch.cat(chunks, dim=0).contiguous()  # [N, T, V]
    labels = np.concatenate(labels_acc)
    return logits_seq, labels


@torch.no_grad()
def _bias_sweep(
    policy: OccupancyPolicy, logits_seq: torch.Tensor, labels: np.ndarray,
    hierarchy: HcatHierarchy, device: torch.device, biases: list[float],
) -> list[dict[str, float]]:
    """Derive a hard trajectory per bias from cached per-cutoff publish_logits."""
    info = policy.info
    subtree_mask = policy.subtree_mask
    eye = torch.eye(policy.V, device=device)
    n, T, _ = logits_seq.shape
    results: list[dict[str, float]] = []
    for b in biases:
        node = torch.zeros(n, dtype=torch.long, device=device)
        traj = np.empty((n, T), dtype=np.int32)
        for t in range(T):
            logits = logits_seq[:, t, :]
            if b != 0.0:
                logits = logits - b * info[None, :]
            reach = eye[node] @ subtree_mask  # [N, V]
            logits = logits.masked_fill(reach < 0.5, torch.finfo(logits.dtype).min)
            node = logits.argmax(1)
            traj[:, t] = node.cpu().numpy()
        aucst, wrong, mfi = _trajectory_aucst(hierarchy, traj, labels)
        results.append({"bias": b, "aucst": aucst, "mean_wrong": wrong, "mean_final_info": mfi})
    return results


@torch.no_grad()
def _eval_hard(
    policy: OccupancyPolicy, extractor: PrestoFeatureExtractor, loader: DataLoader,
    hierarchy: HcatHierarchy, device: torch.device, biases: list[float],
) -> list[dict[str, float]]:
    # Explicit eval mode for encoder + head + policy (no dropout);
    # cache per-cutoff publish_logits once, sweep biases on the argmax only.
    logits_seq, labels = _publish_logits_sequence(policy, extractor, loader, device)
    results = _bias_sweep(policy, logits_seq, labels, hierarchy, device, biases)
    # ROOT-only sentinel: every parcel stays at ROOT (node 0) all cutoffs.
    # Must yield AUCST=0, wrong=0 (ROOT covers all classes but has information 0).
    n_tot = logits_seq.shape[0]
    root_traj = np.zeros((n_tot, N_CUTOFFS), dtype=np.int32)
    raucst, rwrong, rmfi = _trajectory_aucst(hierarchy, root_traj, labels)
    results.append({"bias": "ROOT", "aucst": raucst, "mean_wrong": rwrong, "mean_final_info": rmfi})
    return results


def _calibrate_hsc(
    hierarchy: HcatHierarchy, cal_post: np.ndarray, cal_labels: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Same-tree projected HSC baseline on cal: max AUCST s.t. wrong<=0.10.

    Returns (theta, aucst, projected_nodes[N,T]). The projected nodes are the
    source-calibrated HSC trajectory used as the imitation teacher and the
    comparison baseline.
    """
    best = None
    for thr in np.linspace(0.01, 0.99, 99):
        nodes = np.stack(
            [same_tree_hsc_climbing(hierarchy, cal_post[:, t, :], float(thr)) for t in range(N_CUTOFFS)],
            axis=1,
        )
        proj = monotone_project_tree(hierarchy, nodes)
        m = hierarchical_trajectory_metrics(hierarchy, proj, cal_labels, list(MONTH_ENDS))
        if m["mean_wrong_branch_rate"] <= RISK_TARGET + 1e-9 and (
            best is None or m["auc_correct_information_time"] > best[1]
        ):
            best = (float(thr), float(m["auc_correct_information_time"]), proj)
    assert best is not None
    return best[0], best[1], best[2]


def _hsc_trajectory(hierarchy: HcatHierarchy, post: np.ndarray, theta: float) -> np.ndarray:
    """Source-theta projected HSC trajectory on an arbitrary split."""
    nodes = np.stack(
        [same_tree_hsc_climbing(hierarchy, post[:, t, :], theta) for t in range(N_CUTOFFS)], axis=1
    )
    return monotone_project_tree(hierarchy, nodes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--region-split-json", type=Path, required=True,
                        help="region-filtered split json (train/val=non-heldout, test=heldout region)")
    parser.add_argument("--baseline-run", type=Path, required=True,
                        help="A2 region-clean Presto baseline run dir (config.json + best.pt)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eurocrops-ssl-source", type=Path, required=True)
    parser.add_argument("--eurocropsml-source", type=Path, required=True)
    parser.add_argument("--pretrained-weights", type=Path, required=True)
    parser.add_argument("--presto-cache-root", type=Path, required=True)
    parser.add_argument("--freeze-encoder", action="store_true", default=True)
    parser.add_argument("--imitation-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--policy-learning-rate", type=float, default=3e-4)
    parser.add_argument("--ce-weight", type=float, default=0.3)
    parser.add_argument("--rho-train", type=float, default=0.08)
    parser.add_argument("--lambda-init", type=float, default=1.0)
    parser.add_argument("--lambda-lr", type=float, default=0.05)
    parser.add_argument("--temp-start", type=float, default=1.0)
    parser.add_argument("--temp-end", type=float, default=0.3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--biases", type=float, nargs="+",
        default=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                 12.0, 14.0, 16.0, 18.0, 20.0],
        help="sweep extends toward the ROOT endpoint",
    )
    args = parser.parse_args()

    _seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    base_cfg = json.loads((args.baseline_run / "config.json").read_text(encoding="utf-8"))
    classes = tuple(base_cfg["classes"])

    scenario = build_lv_region_scenario(args.region_split_json, classes)
    print(json.dumps({
        "step": "scenario", "heldout_region": scenario.heldout_region,
        "n_train": len(scenario.train_files), "n_cal": len(scenario.cal_files),
        "n_heldout": len(scenario.heldout_files), "n_classes": len(classes),
    }), flush=True)

    datasets = {
        split: PackedPrestoDataset(
            args.packed_root, files, classes, args.presto_cache_root
        )
        for split, files in (
            ("train", scenario.train_files),
            ("cal", scenario.cal_files),
            ("heldout", scenario.heldout_files),
        )
    }
    common = {
        "batch_size": args.batch_size, "num_workers": args.workers,
        "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0,
    }
    loaders = {k: DataLoader(v, shuffle=(k == "train"), **common) for k, v in datasets.items()}

    classifier = PrestoCropClassifier(
        len(classes), args.eurocrops_ssl_source, args.eurocropsml_source,
        args.pretrained_weights, freeze_encoder=False,
    ).to(device)
    base_ckpt = torch.load(args.baseline_run / "best.pt", map_location=device, weights_only=True)
    classifier.load_state_dict(base_ckpt["model"])
    extractor = PrestoFeatureExtractor(classifier).to(device)

    # confusion tree (fixed HCAT taxonomy) + cal-calibrated HSC theta (imitation teacher)
    hierarchy = HcatHierarchy.from_classes(classes)
    cal_post, cal_labels = _encoder_posterior_presto(classifier, loaders["cal"], len(classes), device)
    hsc_theta, hsc_cal_aucst, _ = _calibrate_hsc(hierarchy, cal_post, cal_labels)
    print(json.dumps({
        "step": "hsc_theta_calibrated", "theta": round(hsc_theta, 4),
        "cal_hsc_aucst": round(hsc_cal_aucst, 4), "n_nodes": len(hierarchy.nodes),
    }), flush=True)

    policy = OccupancyPolicy(hierarchy, args.d_model).to(device)
    try:
        policy.leaf_head.weight.data.copy_(classifier.head.weight.data)
        policy.leaf_head.bias.data.copy_(classifier.head.bias.data)
    except Exception:
        pass
    # E0: freeze encoder + posterior head -> mass/argmax_leaf/is_on_path use the
    # FIXED baseline posterior that produces the HSC reference.
    for p in classifier.parameters():
        p.requires_grad_(False)
    policy.leaf_head.weight.requires_grad_(False)
    policy.leaf_head.bias.requires_grad_(False)

    groups = [{"params": [p for p in policy.parameters() if p.requires_grad],
               "lr": args.policy_learning_rate}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-2)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps({**vars(args), "classes": list(classes), "n_nodes": len(hierarchy.nodes),
                    "hsc_theta": hsc_theta, "hsc_cal_aucst": hsc_cal_aucst,
                    "n_train": len(scenario.train_files), "n_cal": len(scenario.cal_files),
                    "n_heldout": len(scenario.heldout_files), "heldout_region": scenario.heldout_region},
                   indent=2, default=str), encoding="utf-8")

    lam = args.lambda_init
    best_score = -math.inf
    for epoch in range(args.epochs):
        use_imitation = epoch < args.imitation_epochs
        # E0: encoder + leaf_head stay frozen throughout; only publish_net trains.
        policy.train()
        extractor.m.eval()
        temp = args.temp_start + (args.temp_end - args.temp_start) * epoch / max(args.epochs - 1, 1)
        loss_sum = 0.0
        metric_acc: dict[str, float] = {}
        count = 0
        started = time.time()
        for inputs, mask, centers, labels in loaders["train"]:
            inputs = inputs.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            centers = centers.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                out = policy.rollout(extractor, inputs, mask, centers, labels, temp, 0.0)
                u = out["soft_aucst"].mean()
                r = out["soft_risk"].mean()
                ce = out["leaf_ce"].mean()
                if use_imitation:
                    # projected (causal monotone) HSC teacher, not independent
                    # Per-cutoff climbing: imitation must reproduce the
                    # executable hold-or-descend trajectory, which is the same
                    # causal projection used by the projected-HSC comparator).
                    _nodes = np.stack(
                        [same_tree_hsc_climbing(
                            hierarchy, out["posterior_seq"][_t].cpu().numpy(), hsc_theta)
                         for _t in range(N_CUTOFFS)],
                        axis=1,
                    )
                    _proj_teacher = monotone_project_tree(hierarchy, _nodes)  # [N, T] causal
                    im = torch.zeros((), device=device)
                    for _t in range(N_CUTOFFS):
                        _teacher = torch.as_tensor(_proj_teacher[:, _t], dtype=torch.long, device=device)
                        im = im + nn.functional.cross_entropy(out["raw_logits_seq"][_t], _teacher)
                    loss = im / N_CUTOFFS
                else:
                    aug = 0.5 * torch.relu(r - args.rho_train) ** 2
                    loss = -u + args.ce_weight * ce + lam * (r - args.rho_train) + aug
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            if not use_imitation:
                lam = max(0.0, lam + args.lambda_lr * (float(r.detach()) - args.rho_train))
                lam = min(lam, 100.0)
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
            for key, value in {"u": float(u.detach()), "r": float(r.detach()),
                               "ce": float(ce.detach()), "lam": lam}.items():
                metric_acc[key] = metric_acc.get(key, 0.0) + value * len(labels)
        metric_avg = {k: v / max(count, 1) for k, v in metric_acc.items()}
        val = _eval_hard(policy, extractor, loaders["cal"], hierarchy, device, args.biases)
        record = {
            "epoch": epoch + 1, "phase": "imitation" if use_imitation else "decision",
            "train_loss": loss_sum / count, "train_metrics": metric_avg, "temp": temp,
            "cal_hard": val, "seconds": time.time() - started,
        }
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        feasible = [v for v in val if v["mean_wrong"] <= RISK_TARGET]
        score = max((v["aucst"] for v in feasible), default=-1.0)
        if score > best_score:
            best_score = score
            torch.save(
                {"policy": policy.state_dict(), "classifier": classifier.state_dict(),
                 "classes": list(classes), "epoch": epoch + 1, "hsc_theta": hsc_theta},
                args.output / "best.pt",
            )

    # ---- held-out evaluation (opened ONCE) ----
    ckpt = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    extractor.m.eval()
    held_post, held_labels = _encoder_posterior_presto(classifier, loaders["heldout"], len(classes), device)
    held_hsc_traj = _hsc_trajectory(hierarchy, held_post, hsc_theta)
    held_hsc_aucst, held_hsc_wrong, held_hsc_mfi = _trajectory_aucst(hierarchy, held_hsc_traj, held_labels)
    # SECONDARY only: full bias sweep on heldout as oracle frontier (target
    # labels for diagnostics). The SOURCE-SELECTED primary (single bias chosen on
    # source-cal) is computed by eval_occupancy_presto_primary.py and must NOT be
    # re-selected on heldout labels; a target-oracle operating point is invalid.
    policy_val = _eval_hard(policy, extractor, loaders["heldout"], hierarchy, device, args.biases)
    payload = {
        "step": "heldout_secondary_oracle_frontier",
        "heldout_region": scenario.heldout_region,
        "n_heldout": len(scenario.heldout_files),
        "hsc_theta_source": hsc_theta,
        "cal_hsc_aucst": hsc_cal_aucst,
        "heldout_hsc_aucst": held_hsc_aucst,
        "heldout_hsc_wrong": held_hsc_wrong,
        "heldout_policy_full_sweep": policy_val,
        "note": "secondary oracle frontier; primary (source-selected bias) via eval_occupancy_presto_primary.py",
    }
    (args.output / "heldout_secondary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "best_cal_score": best_score,
                       "heldout_primary": "run eval_occupancy_presto_primary.py"}), flush=True)


if __name__ == "__main__":
    main()
